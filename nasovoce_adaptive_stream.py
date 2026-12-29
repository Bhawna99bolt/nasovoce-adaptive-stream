# Copyright (c) 2026 Bhawna Ahirwar | MIT License
"""Zero-dependency 16 kHz dual-channel NasoVoce adaptive streaming PoC.

Input convention: Vib is the left channel; Mic is the right channel.
This is a signal-processing prototype, not a clinical or validated speech codec.
"""
import cmath
import math
from collections import deque

SAMPLE_RATE = 16000
FRAME_SIZE = 320
HOP_SIZE = 160
EPSILON = 1.0e-12


def _rms(values):
    if not values:
        return 0.0
    return math.sqrt(sum(float(x) * float(x) for x in values) / len(values))


def _fft(values, inverse=False):
    """In-place-style iterative radix-2 FFT; returns a new complex list."""
    n = len(values)
    if n == 0 or (n & (n - 1)):
        raise ValueError("FFT length must be a non-zero power of two")
    out = [complex(v) for v in values]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]
    size = 2
    sign = 1.0 if inverse else -1.0
    while size <= n:
        angle = sign * 2.0 * math.pi / size
        root = cmath.exp(1j * angle)
        half = size >> 1
        for start in range(0, n, size):
            w = 1.0 + 0.0j
            for k in range(start, start + half):
                even = out[k]
                odd = w * out[k + half]
                out[k] = even + odd
                out[k + half] = even - odd
                w *= root
        size <<= 1
    if inverse:
        out = [v / n for v in out]
    return out


def _pad_fft(values, n=512):
    if len(values) > n:
        raise ValueError("frame exceeds FFT size")
    return _fft(list(values) + [0.0] * (n - len(values)))


class NasalPatencyCalibrator:
    """Online spectral-tilt equalizer; reference tilt is set during a healthy fit."""
    def __init__(self, sample_rate=SAMPLE_RATE, calibration_seconds=3.0):
        self.sample_rate = sample_rate
        self.required_samples = int(sample_rate * calibration_seconds)
        self.reference_tilt_db = 0.0
        self.observed_log_tilt = 0.0
        self._sum_log_tilt = 0.0
        self._count = 0
        self._elapsed = 0
        self.correction_db = 0.0
        self.calibrated = False

    def set_reference_tilt_db(self, tilt_db):
        self.reference_tilt_db = float(tilt_db)

    def observe(self, vib, mic):
        """Accumulate a low/high spectral tilt estimate from paired 20 ms frames."""
        if len(vib) != len(mic) or not mic:
            raise ValueError("vib and mic must be non-empty frames of equal length")
        n = 512
        vf = _pad_fft(vib, n)
        mf = _pad_fft(mic, n)
        split = n // 8
        low_m = sum(abs(mf[k]) for k in range(2, split))
        high_m = sum(abs(mf[k]) for k in range(split, n // 2))
        low_v = sum(abs(vf[k]) for k in range(2, split))
        high_v = sum(abs(vf[k]) for k in range(split, n // 2))
        mic_tilt = 20.0 * math.log10((high_m + EPSILON) / (low_m + EPSILON))
        vib_tilt = 20.0 * math.log10((high_v + EPSILON) / (low_v + EPSILON))
        tilt = mic_tilt - vib_tilt
        self._sum_log_tilt += tilt
        self._count += 1
        self._elapsed += len(mic)
        if self._elapsed >= self.required_samples:
            self.observed_log_tilt = self._sum_log_tilt / max(1, self._count)
            self.correction_db = max(-12.0, min(12.0,
                self.reference_tilt_db - self.observed_log_tilt))
            self.calibrated = True
        return self.correction_db

    def apply(self, spectrum, fft_size=None):
        """Apply a smooth high-frequency shelf correction to a complex spectrum."""
        n = fft_size or len(spectrum)
        if not self.calibrated or not spectrum:
            return list(spectrum)
        out = []
        for k, value in enumerate(spectrum):
            folded = min(k, n - k)
            fraction = min(1.0, max(0.0, folded / max(1.0, n / 2.0)))
            gain_db = self.correction_db * fraction
            gain = 10.0 ** (gain_db / 20.0)
            out.append(value * gain)
        return out


class TactilePulseEncoder:
    """Encodes a discreet acknowledgment as a normalized temple-actuator envelope."""
    def __init__(self, sample_rate=200):
        self.sample_rate = sample_rate

    def encode(self, duration_ms=90, amplitude=0.35, frequency_hz=160):
        if duration_ms <= 0 or not 0.0 <= amplitude <= 1.0:
            raise ValueError("duration_ms must be positive and amplitude in [0, 1]")
        count = max(1, int(self.sample_rate * duration_ms / 1000.0))
        ramp = max(1, int(count * 0.18))
        pulse = []
        for i in range(count):
            envelope = min(1.0, (i + 1) / ramp, (count - i) / ramp)
            pulse.append(amplitude * max(0.0, envelope) *
                         math.sin(2.0 * math.pi * frequency_hz * i / self.sample_rate))
        return pulse


class NasovoceAdaptiveStream:
    """Causal 20 ms spectral processor with adaptive dual-sensor gating."""
    def __init__(self, sample_rate=SAMPLE_RATE, frame_size=FRAME_SIZE,
                 noise_floor_rms=0.01, calibration_seconds=3.0):
        if sample_rate != 16000 or frame_size != 320:
            raise ValueError("PoC is fixed at 16 kHz and 320-sample frames")
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.noise_floor_rms = max(EPSILON, float(noise_floor_rms))
        self.mode = "Mic"
        self.weights = (1.0, 0.0)
        self.coherence = 0.0
        self.snr_db = 0.0
        self._noise_alpha = 0.015
        self._noise_samples = deque(maxlen=100)
        self.calibrator = NasalPatencyCalibrator(sample_rate, calibration_seconds)
        self.tactile = TactilePulseEncoder()
        self._input_vib = []
        self._input_mic = []
        self._ola_tail = [0.0] * HOP_SIZE
        self.frames_processed = 0

    def _estimate_coherence(self, vib, mic):
        vf = _pad_fft(vib)
        mf = _pad_fft(mic)
        cross = sum(vf[k] * mf[k].conjugate() for k in range(2, 128))
        pv = sum(abs(vf[k]) ** 2 for k in range(2, 128))
        pm = sum(abs(mf[k]) ** 2 for k in range(2, 128))
        return min(1.0, abs(cross) ** 2 / (pv * pm + EPSILON))

    def _update_gate(self, vib, mic, noise_rms=None):
        mic_rms = _rms(mic)
        if noise_rms is not None:
            if noise_rms <= 0:
                raise ValueError("noise_rms must be positive")
            self.noise_floor_rms = float(noise_rms)
        else:
            # Conservative online floor tracking: update only on low-energy frames.
            if mic_rms < self.noise_floor_rms * 2.5:
                self.noise_floor_rms = ((1.0 - self._noise_alpha) *
                    self.noise_floor_rms + self._noise_alpha * max(mic_rms, EPSILON))
        self.snr_db = 20.0 * math.log10((mic_rms + EPSILON) /
                                        (self.noise_floor_rms + EPSILON))
        self.coherence = self._estimate_coherence(vib, mic)
        if self.snr_db <= 0.0:
            self.mode = "Vib-Only"
            self.weights = (1.0, 0.0)
        elif self.snr_db < 8.0:
            # Moderate noise: coherent complex fusion, with coherence limiting Mic.
            mic_weight = 0.15 + 0.35 * self.coherence
            self.mode = "Mic+Vib"
            self.weights = (1.0 - mic_weight, mic_weight)
        else:
            self.mode = "Mic"
            self.weights = (0.0, 1.0)
        return self.snr_db

    def process_frame(self, vib, mic, noise_rms=None, calibrate=True):
        """Process exactly one 20 ms frame and return 320 enhanced samples."""
        if len(vib) != self.frame_size or len(mic) != self.frame_size:
            raise ValueError("each channel must contain exactly 320 samples")
        self._update_gate(vib, mic, noise_rms)
        if calibrate:
            self.calibrator.observe(vib, mic)
        vf = _pad_fft(vib)
        mf = _pad_fft(mic)
        wv, wm = self.weights
        fused = []
        for k in range(512):
            # Align vibration phase to Mic where coherent; do not trust incoherent bins.
            phase = cmath.phase(mf[k]) - cmath.phase(vf[k])
            aligned_vib = vf[k] * cmath.exp(1j * phase)
            coherence_weight = self.coherence
            guided_vib = vf[k] * (1.0 - coherence_weight) + aligned_vib * coherence_weight
            fused.append(wv * guided_vib + wm * mf[k])
        # Wiener-like spectral floor suppression, retaining near-field Vib guidance.
        effective_floor = min(self.noise_floor_rms, _rms(vib) * 0.1) if self.mode == "Vib-Only" else self.noise_floor_rms
        noise_power = (effective_floor ** 2) * 512.0
        enhanced = []
        for k, value in enumerate(fused):
            power = abs(value) ** 2
            gain = max(0.08, min(1.0, (power - noise_power) /
                                  (power + noise_power + EPSILON)))
            # Preserve low-level unvoiced turbulence when Vib carries coherent detail.
            if 8 <= k <= 220 and self.coherence > 0.35:
                gain = max(gain, 0.35 + 0.35 * self.coherence)
            enhanced.append(value * gain)
        enhanced = self.calibrator.apply(enhanced, 512)
        time = _fft(enhanced, inverse=True)
        result = []
        for i in range(self.frame_size):
            window = 0.5 - 0.5 * math.cos(2.0 * math.pi * i /
                                           (self.frame_size - 1))
            result.append(time[i].real)
        self.frames_processed += 1
        return result

    def push(self, vib_samples, mic_samples, noise_rms=None):
        """Accept arbitrary chunks; return samples available after 20 ms frame fill.

        50%-overlapped Hann analysis/synthesis frames are combined with normalized
        overlap-add. The first output is available after the first 320 input samples.
        """
        if len(vib_samples) != len(mic_samples):
            raise ValueError("Vib and Mic chunks must have equal length")
        self._input_vib.extend(float(x) for x in vib_samples)
        self._input_mic.extend(float(x) for x in mic_samples)
        output = []
        while len(self._input_vib) >= self.frame_size:
            vib = self._input_vib[:self.frame_size]
            mic = self._input_mic[:self.frame_size]
            del self._input_vib[:HOP_SIZE]
            del self._input_mic[:HOP_SIZE]
            self._update_gate(vib, mic, noise_rms)
            self.calibrator.observe(vib, mic)
            vf, mf = _pad_fft(vib), _pad_fft(mic)
            wv, wm = self.weights
            fused = []
            for k in range(512):
                phase = cmath.phase(mf[k]) - cmath.phase(vf[k])
                aligned = vf[k] * cmath.exp(1j * phase)
                fused.append(wv * (vf[k] * (1.0 - self.coherence) +
                                   aligned * self.coherence) + wm * mf[k])
            effective_floor = min(self.noise_floor_rms, _rms(vib) * 0.1) if self.mode == "Vib-Only" else self.noise_floor_rms
            floor = effective_floor ** 2 * 512.0
            spec = [v * max(0.08, min(1.0, (abs(v) ** 2 - floor) /
                                      (abs(v) ** 2 + floor + EPSILON)))
                    for v in fused]
            spec = self.calibrator.apply(spec, 512)
            time = _fft(spec, inverse=True)
            windowed = []
            for i in range(self.frame_size):
                win = 0.5 - 0.5 * math.cos(2.0 * math.pi * i /
                                            (self.frame_size - 1))
                windowed.append(time[i].real * win)
            # Normalize the overlapping Hann windows (sum of squares).
            first = []
            for i in range(HOP_SIZE):
                win_a = 0.5 - 0.5 * math.cos(2.0 * math.pi * i /
                                              (self.frame_size - 1))
                win_b = 0.5 - 0.5 * math.cos(2.0 * math.pi * (i + HOP_SIZE) /
                                              (self.frame_size - 1))
                denom = win_a * win_a + win_b * win_b + EPSILON
                first.append((self._ola_tail[i] + windowed[i]) / denom)
            output.extend(first)
            self._ola_tail = windowed[HOP_SIZE:]
            self.frames_processed += 1
        return output

    def acknowledgment_pulse(self, duration_ms=90, amplitude=0.35):
        return self.tactile.encode(duration_ms, amplitude)


def interleaved_stereo_to_channels(samples):
    """Split interleaved [Vib-left, Mic-right] samples into two channel lists."""
    if len(samples) % 2:
        raise ValueError("interleaved stereo input must have an even sample count")
    return list(samples[0::2]), list(samples[1::2])
