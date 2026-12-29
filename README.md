# NasoVoce Adaptive Stream — PoC

**Copyright (c) 2026 Bhawna Ahirwar | MIT License**

A standard-library-only Python 3.8+ prototype for adaptive dual-channel,
nose-mounted whisper-speech sensing. The input is 16 kHz interleaved stereo:
**Vib on Left, Mic on Right**. The processor can also be used with separate
channel arrays.

## Research framing

This repository is an engineering PoC organized around the paper named in the
project brief:

> Jun Rekimoto, Yu Nishimura, and Bojian Yang, “NasoVoce: A Nose-Mounted
> Low-Audibility Speech Interface for Always-Available Speech Interaction,”
> ACM CHI ’26.

The implementation maps to the requested paper sections and themes as follows:

| Paper area named in the brief | PoC mapping |
| --- | --- |
| Section 4 — future work | A causal, 20 ms (320 samples) frame path, radix-2 complex FFT, phase-guided spectral processing, and 50% overlapped chunk streaming. |
| Section 5.1 — adaptive sensor fusion | Cross-spectral coherence and an online/seedable acoustic noise floor drive three input modes: Mic, Mic+Vib, and Vib-Only. At SNR ≤ 0 dB, the Mic weight is zero. |
| Section 6 — adaptive sensor fusion strategy | Coherent vibration guidance is used when the Mic remains useful; low-SNR Mic frames are excluded rather than allowed to corrupt the fused estimate. |
| Section 6 — physiological variability | A three-second spectral-tilt observation window estimates a bounded high-frequency shelf correction; a tactile pulse envelope provides a non-visual acknowledgment encoding. |

**Scope note:** This is a standalone, reproducible signal-processing scaffold, not a
reimplementation of the paper's learned D-DCCRN model, not a claim of measured
wearable performance, and not evidence of clinical nasal-patency diagnosis.
The brief supplies the paper title and section targets but not the paper text;
the table describes the requested design correspondence, not independently
verified quotations or a claim that these algorithms appear verbatim in the paper.

## Files

- `nasovoce_adaptive_stream.py` — FFT, SNR/coherence gating, spectral enhancement,
  streaming overlap-add path, nasal-tilt calibration, and tactile pulse encoder.
- `test_nasovoce_stream.py` — standard-library `unittest` verification.
- `README.md` — architecture, use, and limitations.

## Quick start

```bash
python test_nasovoce_stream.py
```

Expected terminal success line:

```text
PASS: nasovoce-adaptive-stream PoC verified
```

No third-party packages are required.

## Minimal use

```python
from nasovoce_adaptive_stream import NasovoceAdaptiveStream

processor = NasovoceAdaptiveStream(noise_floor_rms=0.01)

# Each input contains 320 floating-point samples (20 ms at 16 kHz).
enhanced = processor.process_frame(vib_left_320, mic_right_320)

print(processor.mode, processor.snr_db, processor.coherence)
acknowledgment = processor.acknowledgment_pulse()
```

For chunked operation, pass equal-length channel chunks to `push()`. It buffers
until a complete 320-sample analysis frame is available and returns 160-sample
hop output. With 50% overlap, the first result is available after the first
20 ms frame has been collected. `process_frame()` returns one full frame and is
provided for deterministic frame-level integration and testing.

## Adaptive input gating

The processor computes a magnitude-squared cross-spectral coherence estimate
over the useful positive-frequency bins and estimates Mic SNR relative to
`noise_floor_rms`. If `noise_rms` is passed to `process_frame()` or `push()`, it
is used as the current noise-floor observation; this is useful for controlled
experiments and external noise estimators. Otherwise, a conservative low-energy
EMA updates the floor.

| Estimated Mic SNR | Mode | Mic contribution |
| --- | --- | ---: |
| SNR ≤ 0 dB | `Vib-Only` | 0 |
| 0 dB < SNR < 8 dB | `Mic+Vib` | Coherence-limited |
| SNR ≥ 8 dB | `Mic` | 1 |

The `weights` tuple is ordered `(Vib, Mic)`. In Mic mode it is `(0, 1)`; in
Vib-Only mode it is `(1, 0)`. The moderate-noise path phase-aligns Vib bins to
the Mic phase where coherence supports doing so.

## Whisper enhancement and latency

Frames are 320 samples at 16 kHz (20 ms). A 512-point radix-2 complex FFT is
used with zero-padding; the inverse transform is followed by a noise-floor
spectral gain and optional nasal equalization. `push()` uses 50% overlapping
Hann analysis/synthesis and normalized overlap-add.

The test suite checks processing wall time against a 20 ms compute budget on
the machine running the test. This is a local PoC budget check, not a hard
real-time guarantee: Python scheduling, CPU load, interpreter build, and
hardware affect timing. Production firmware should use a bounded-latency DSP
implementation and measure end-to-end capture-to-actuator latency on target
hardware.

## Nasal-patency tilt calibration

`NasalPatencyCalibrator` accumulates the Mic-to-Vib low/high spectral
transfer tilt over three seconds (150 nominal 20 ms frames). Set a reference
tilt from a known-good fit with `set_reference_tilt_db()`. After the observation
window, it applies a bounded ±12 dB high-frequency shelf correction. The
current API uses a fixed reference value; a production system should store a
per-user baseline, reject speech/noise contamination, track fit confidence,
and avoid interpreting the estimate as a medical measurement.

## Tactile confirmation

`acknowledgment_pulse()` returns a short, ramped sinusoidal actuator envelope
(default 90 ms, amplitude 0.35). It is an encoding only; it does not drive
hardware. Calibrate actuator frequency, amplitude, and safety limits for the
actual temple-frame transducer before use.

## Integration and safety limits

- Samples are normalized floating-point values; the PoC does not open a
  microphone, manage audio devices, or perform hardware I/O.
- The channel order is fixed: Vib Left, Mic Right.
- The DFT is implemented with `cmath` and `math`; no NumPy, SciPy, or ML runtime.
- The prototype does not include beamforming, learned source separation,
  voice activity detection, echo cancellation, codec packetization, or a
  validated D-DCCRN implementation.
- Noise-floor calibration and SNR thresholds require tuning against real
  sensor placement, gain staging, room acoustics, and individual users.
- Tactile output must be validated for comfort and applicable device limits.

## License

MIT License. Copyright (c) 2026 Bhawna Ahirwar.
