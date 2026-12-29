# Copyright (c) 2026 Bhawna Ahirwar | MIT License
"""Standard-library self-checks for nasovoce_adaptive_stream.py."""
import math
import random
import time
import unittest

from nasovoce_adaptive_stream import (
    FRAME_SIZE, SAMPLE_RATE, NasalPatencyCalibrator, NasovoceAdaptiveStream,
)


def tone(freq, amplitude, phase=0.0):
    return [amplitude * math.sin(2.0 * math.pi * freq * i / SAMPLE_RATE + phase)
            for i in range(FRAME_SIZE)]


class NasovoceStreamTests(unittest.TestCase):
    def setUp(self):
        self.vib = tone(200.0, 0.04)

    def test_dynamic_mode_switching_at_plus15_zero_and_minus10_db(self):
        processor = NasovoceAdaptiveStream(noise_floor_rms=0.01)
        cases = [
            (15.0, 0.0794328235, "Mic"),
            (0.0, 0.01414, "Vib-Only"),
            (-10.0, 0.00447213595, "Vib-Only"),
        ]
        for expected_snr, amplitude, expected_mode in cases:
            mic = tone(200.0, amplitude)
            processor.process_frame(self.vib, mic, noise_rms=0.01,
                                    calibrate=False)
            self.assertAlmostEqual(processor.snr_db, expected_snr, delta=0.15)
            self.assertEqual(processor.mode, expected_mode)

    def test_moderate_noise_uses_phase_coherent_fusion(self):
        processor = NasovoceAdaptiveStream(noise_floor_rms=0.01)
        processor.process_frame(self.vib, tone(200.0, 0.0178),
                                noise_rms=0.01, calibrate=False)
        self.assertEqual(processor.mode, "Mic+Vib")
        self.assertGreaterEqual(sum(processor.weights), 0.999)

    def test_frame_processing_latency_under_20ms(self):
        processor = NasovoceAdaptiveStream(noise_floor_rms=0.001)
        mic = tone(330.0, 0.04)
        # Warm up interpreter and measure several independent 20 ms frames.
        processor.process_frame(self.vib, mic, noise_rms=0.001,
                                calibrate=False)
        durations = []
        for _ in range(5):
            start = time.perf_counter()
            processor.process_frame(self.vib, mic, noise_rms=0.001,
                                    calibrate=False)
            durations.append(time.perf_counter() - start)
        self.assertLess(max(durations), 0.020,
                        "DSP compute time exceeded the 20 ms frame budget")

    def test_nasal_patency_attenuation_recovery(self):
        calibrator = NasalPatencyCalibrator(calibration_seconds=3.0)
        calibrator.set_reference_tilt_db(0.0)
        low = tone(250.0, 0.05)
        high = tone(3000.0, 0.05)
        reference = [a + b for a, b in zip(low, high)]
        attenuated = [a + 0.25 * b for a, b in zip(low, high)]
        for _ in range(150):  # 150 x 20 ms = 3 seconds at 16 kHz.
            calibrator.observe(reference, attenuated)
        self.assertTrue(calibrator.calibrated)
        self.assertGreater(calibrator.correction_db, 8.0)
        before = calibrator.observed_log_tilt
        self.assertLess(before, -8.0)
        spectrum = [0j] * 512
        spectrum[8] = 1.0 + 0j
        spectrum[96] = 0.25 + 0j
        corrected = calibrator.apply(spectrum, 512)
        self.assertGreater(abs(corrected[96]), abs(spectrum[96]) * 1.45)

    def test_whisper_spectral_enhancement_reduces_mic_noise(self):
        random.seed(7)
        processor = NasovoceAdaptiveStream(noise_floor_rms=0.04)
        clean = tone(400.0, 0.05)
        mic = [s + random.uniform(-0.07, 0.07) for s in clean]
        mic_rms = math.sqrt(sum(x * x for x in mic) / FRAME_SIZE)
        output = processor.process_frame(clean, mic, noise_rms=mic_rms,
                                         calibrate=False)
        # Vib-only gating should isolate the clean near-field reference and the
        # output's projection onto the whisper tone should remain nonzero.
        self.assertEqual(processor.mode, "Vib-Only")
        projection = sum(x * y for x, y in zip(output, clean))
        self.assertGreater(abs(projection), 0.01)
        residual = [x - (projection / sum(y * y for y in clean)) * y
                    for x, y in zip(output, clean)]
        output_residual = math.sqrt(sum(x * x for x in residual) / FRAME_SIZE)
        input_residual = math.sqrt(sum((x - y) ** 2 for x, y in zip(mic, clean))
                                   / FRAME_SIZE)
        self.assertLess(output_residual, input_residual)

    def test_chunked_stream_emits_after_frame_fill(self):
        processor = NasovoceAdaptiveStream(noise_floor_rms=0.001)
        vib = self.vib * 2
        mic = tone(220.0, 0.04) * 2
        self.assertEqual(processor.push(vib[:160], mic[:160]), [])
        first = processor.push(vib[160:320], mic[160:320])
        self.assertEqual(len(first), 160)
        second = processor.push(vib[320:], mic[320:])
        self.assertEqual(len(second), 320)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(NasovoceStreamTests)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("PASS: nasovoce-adaptive-stream PoC verified")
