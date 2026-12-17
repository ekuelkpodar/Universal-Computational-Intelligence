# Engine 28 — Signal Processing Engine (`signal_processing`)

## Problem solved
Analysis and conditioning of uniformly sampled one-dimensional signals: spectra, power spectral
density, time–frequency maps, filtering, wavelet analysis and denoising, peak detection, delay
estimation, envelopes, features and resampling. Every output carries `sampling_rate`, `unit`,
`n_samples`, `duration_s` and `nyquist_hz`.

## Scientific & mathematical foundations
- DFT via FFT with window coherent-gain correction (a sinusoid of amplitude A peaks at A); frequency
  axis `k·fs/N`; resolution `fs/N`.
- PSD: periodogram and Welch's averaged modified periodogram (variance reduction at the cost of
  resolution); Parseval check `∫PSD df ≈ Var(x)`.
- STFT spectrogram with explicit time/frequency resolution trade-off `(nperseg − noverlap)/fs`, `fs/nperseg`.
- IIR design (Butterworth, Chebyshev I, elliptic) in second-order sections; FIR window design
  (`firwin`); zero-phase forward–backward filtering (`sosfiltfilt`/`filtfilt`, effective order ×2);
  frequency response; stability from pole radii.
- DWT multilevel decomposition (`wavedec`/`waverec`), energy per level, approximate dyadic bands;
  VisuShrink denoising: `σ̂ = MAD(d₁)/0.6745`, threshold `σ̂√(2 ln N)`.
- CWT scalogram with scales mapped from frequencies via the wavelet centre frequency.
- Peaks by `find_peaks` (height, prominence, distance, width); cross-correlation of standardized
  signals with parabolic sub-sample refinement; analytic signal by the Hilbert transform (envelope,
  unwrapped phase, instantaneous frequency); polyphase or Fourier resampling.

## Algorithms
| id | backend | status |
|---|---|---|
| `spectrum` | numpy.fft | implemented |
| `power_spectral_density` | scipy.signal welch/periodogram | implemented |
| `spectrogram` | scipy.signal.spectrogram | implemented |
| `filter` | scipy.signal (butter/cheby1/ellip/firwin) | implemented |
| `wavelet_dwt` | PyWavelets | implemented (requires pywt) |
| `wavelet_cwt` | PyWavelets | implemented (requires pywt) |
| `peak_detection` | scipy.signal.find_peaks | implemented |
| `cross_correlation` | scipy.signal.correlate | implemented |
| `hilbert` | scipy.signal.hilbert | implemented |
| `features` | numpy/scipy | implemented |
| `resample` | scipy.signal.resample_poly / resample | implemented |

## Package integrations
numpy, scipy.signal, PyWavelets (optional extra `signal`). librosa and MNE are optional/planned.

## Inputs
`signal` (list of floats, ≤ 2·10⁶ samples), `sampling_rate` (Hz), `unit`. Filter: `design`, `btype`,
`cutoff_hz` (one or two edges, strictly inside (0, Nyquist)), `order`, ripple/attenuation, `zero_phase`.

## Output interpretation
Frequencies are in Hz; `dominant_frequency_hz` is quantized to the bin width (reported as a
`tolerance` uncertainty). PSD units are `unit²/Hz`. Cross-correlation: a positive lag means `other`
is delayed relative to `signal`. Instantaneous frequency is meaningful only for narrow-band signals.

## Assumptions
Uniform sampling without gaps; local stationarity for spectral estimates; zero-phase filtering is
non-causal; wavelet denoising assumes additive white Gaussian noise.

## Computational complexity
FFT-based methods O(n log n); filtering O(n · order); DWT O(n); CWT O(n_scales · n log n).

## Known limitations
Single channel per request; no Lomb–Scargle for uneven sampling, coherence/cross-spectra, adaptive
filters, EMD or multitaper spectra. Envelope and instantaneous frequency suffer edge effects.

## Example use cases
- Identify mains interference and vibration frequencies in sensor data.
- Band-pass EEG to the alpha band and compute its envelope.
- Estimate the propagation delay between two microphones.

```json
{"engine_id": "signal_processing", "algorithm_id": "filter",
 "inputs": {"signal": [0.0, 0.8, 0.95, 0.31, -0.59, -1.0, -0.59, 0.31, 0.95, 0.81, 0.0, -0.8],
            "sampling_rate": 100, "unit": "mV"},
 "parameters": {"design": "butter", "btype": "lowpass", "cutoff_hz": [10], "order": 2}}
```

## Validation benchmark
`sin(2π·50t) + 0.5 sin(2π·120t) + N(0, 0.5²)`, fs = 1 kHz, 2 s: FFT and Welch recover 50 and 120 Hz within
one bin and the 50 Hz amplitude within 0.1; Butterworth, Chebyshev, elliptic and FIR low-pass filters at
80 Hz attenuate 120 Hz by > 20 dB relative to 50 Hz; DWT reconstruction error < 1e-9 and denoising halves
the RMS error; cross-correlation recovers a 25-sample delay; Hilbert envelope of an AM signal within 0.05
(`tests/engines/test_signal_processing.py`).

## Implementation status
Implemented: all algorithms above. Planned: Lomb–Scargle, multichannel coherence/CSD, adaptive filters,
EMD, multitaper spectra.
