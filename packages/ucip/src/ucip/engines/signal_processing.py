"""Engine 28 — Signal Processing Engine: spectra, PSD, spectrograms, digital filters, wavelets,
peak detection, cross-correlation, analytic signal, features and resampling."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

import numpy as np
from pydantic import Field
from scipy import signal

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample

MAX_SAMPLES = 2_000_000
Window = Literal["hann", "hamming", "blackman", "boxcar", "flattop", "tukey"]


class _Sig(Inputs):
    signal: list[float] = Field(..., min_length=4, description="uniformly sampled signal")
    sampling_rate: float = Field(1.0, gt=0, description="samples per second (Hz)")
    unit: str = Field("", max_length=40, description="physical unit of the signal values, e.g. 'mV'")


def _x(p: _Sig) -> np.ndarray:
    x = as_array(p.signal, "signal", 1)
    if x.size > MAX_SAMPLES:
        raise InputValidationError(f"signal longer than {MAX_SAMPLES} samples")
    return x


def _meta(p: _Sig, n: int) -> dict:
    return {"sampling_rate": p.sampling_rate, "unit": p.unit, "n_samples": n, "duration_s": n / p.sampling_rate,
            "nyquist_hz": p.sampling_rate / 2}


class SpectrumInputs(_Sig):
    window: Window = "hann"
    detrend: Literal["none", "constant", "linear"] = "constant"
    one_sided: bool = True
    n_fft: int | None = Field(None, ge=4, le=2**24, description="zero-padded FFT length")


class PSDInputs(_Sig):
    method: Literal["welch", "periodogram"] = "welch"
    window: Window = "hann"
    nperseg: int | None = Field(None, ge=8)
    scaling: Literal["density", "spectrum"] = "density"


class STFTInputs(_Sig):
    window: Window = "hann"
    nperseg: int = Field(256, ge=8, le=65536)
    noverlap: int | None = Field(None, ge=0)


def _settling_samples(sos: np.ndarray, tol: float = 1e-3, max_n: int = 1_000_000) -> int:
    """Length of an IIR impulse response: last sample whose magnitude exceeds tol times the peak."""
    n = 1024
    while True:
        imp = np.zeros(n)
        imp[0] = 1.0
        h = np.abs(signal.sosfilt(sos, imp))
        above = np.flatnonzero(h > tol * h.max())
        last = int(above[-1]) + 1 if above.size else 1
        if last < n // 2 or n >= max_n:
            return last
        n *= 4


class FilterInputs(_Sig):
    design: Literal["butter", "cheby1", "ellip", "fir"] = "butter"
    btype: Literal["lowpass", "highpass", "bandpass", "bandstop"] = "lowpass"
    cutoff_hz: list[float] = Field(..., min_length=1, max_length=2, description="one edge (low/high-pass) or two (band)")
    order: int = Field(4, ge=1, le=20, description="IIR order or FIR taps/2")
    ripple_db: float = Field(1.0, gt=0, le=20, description="passband ripple (cheby1, ellip)")
    stopband_db: float = Field(40.0, gt=0, le=200, description="stopband attenuation (ellip)")
    zero_phase: bool = True
    padding: Literal["odd", "even", "constant", "none"] = Field(
        "odd", description="zero-phase edge extension (scipy padtype): odd reflection, even reflection, repeat the end "
                           "value, or none")
    padlen: int | None = Field(None, ge=0, description="samples of extension at each end (zero-phase only); default "
                                                       "scipy's short 3 * (2 * sections + 1), or 3 * taps for FIR")


class DWTInputs(_Sig):
    wavelet: str = Field("db4", max_length=20)
    level: int | None = Field(None, ge=1, le=20)
    denoise: bool = False
    threshold_mode: Literal["soft", "hard"] = "soft"


class CWTInputs(_Sig):
    wavelet: Literal["morl", "mexh", "gaus1", "gaus2", "cmor1.5-1.0"] = "morl"
    n_scales: int = Field(64, ge=4, le=512)
    min_freq_hz: float | None = Field(None, gt=0)
    max_freq_hz: float | None = Field(None, gt=0)


class PeakInputs(_Sig):
    height: float | None = None
    prominence: float | None = Field(None, ge=0)
    distance_s: float | None = Field(None, gt=0, description="minimum distance between peaks in seconds")
    width_s: float | None = Field(None, gt=0)
    invert: bool = Field(False, description="find troughs instead of peaks")


class XCorrInputs(_Sig):
    other: list[float] = Field(..., min_length=4, description="second signal (same sampling rate)")
    max_lag_s: float | None = Field(None, gt=0)


class HilbertInputs(_Sig):
    pass


class FeatureInputs(_Sig):
    pass


class LombScargleInputs(Inputs):
    times: list[float] = Field(..., min_length=4, description="sample times in seconds; any spacing, any order")
    values: list[float | None] = Field(..., min_length=4, description="sample values; null or NaN marks a missing "
                                       "sample, which is dropped (with its time)")
    f_min: float | None = Field(None, gt=0, description="lowest frequency in Hz (default 1 / time span)")
    f_max: float | None = Field(None, gt=0, description="highest frequency in Hz (default the mean-rate pseudo-Nyquist "
                                "n / (2 span); uneven sampling can resolve higher frequencies)")
    oversampling: float = Field(5.0, ge=1, le=50, description="frequency grid step = 1 / (oversampling * span)")
    n_bootstrap: int = Field(199, ge=0, le=2000, description="permutations for the false-alarm probability of the "
                             "highest peak (0 = skip)")
    unit: str = Field("", max_length=40)


def _gls(t: np.ndarray, y: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Generalised (floating-mean) Lomb-Scargle power (Zechmeister & Kuerster 2009), equal to the R^2 of a
    least-squares fit of a + b cos(2 pi f t) + c sin(2 pi f t) against a constant."""
    w = np.full(t.size, 1.0 / t.size)
    Y = w @ y
    YY = w @ (y * y) - Y * Y
    out = np.empty(f.size)
    for i0 in range(0, f.size, 512):
        om = 2 * np.pi * f[i0:i0 + 512, None] * t[None, :]
        c, s = np.cos(om), np.sin(om)
        C, S = c @ w, s @ w
        YC, YS = (c * y) @ w - Y * C, (s * y) @ w - Y * S
        CC, SS, CS = (c * c) @ w - C * C, (s * s) @ w - S * S, (c * s) @ w - C * S
        D = CC * SS - CS**2
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i0:i0 + 512] = np.where(D > 1e-12, (SS * YC**2 + CC * YS**2 - 2 * CS * YC * YS) / (YY * D), 0.0)
    return np.clip(out, 0.0, 1.0)


class ResampleInputs(_Sig):
    target_rate: float = Field(..., gt=0)
    method: Literal["polyphase", "fft"] = "polyphase"


class SignalProcessingEngine(Engine):
    id = "signal_processing"
    number = 28
    name = "Signal Processing Engine"
    description = ("Spectral analysis (FFT, Welch/periodogram PSD, STFT spectrograms), IIR/FIR filter design with zero-phase "
                   "filtering and frequency responses, discrete and continuous wavelet transforms with denoising, peak "
                   "detection, cross-correlation lag estimation, analytic-signal envelope and instantaneous frequency, "
                   "signal features and resampling. Sampling rate and units are preserved in every output.")
    subsystem = "signals-and-dynamics"
    domains = ["engineering", "neuroscience", "physics", "geophysics", "acoustics", "biomedical", "communications"]
    primary_packages = ["numpy", "scipy", "PyWavelets"]
    optional_packages = ["librosa", "mne"]
    data_modalities = ["time-series", "uniformly-sampled-signals"]
    assumptions = ["Signals are uniformly sampled at `sampling_rate` without gaps.",
                   "Spectral estimates assume (local) stationarity."]
    limitations = [f"In-memory signals up to {MAX_SAMPLES} samples; single-channel per request.",
                   "Non-uniform sampling (Lomb-Scargle) and multichannel/array processing are not provided."]
    planned = ["Lomb-Scargle periodogram for uneven sampling", "multichannel coherence / cross-spectral density",
               "adaptive filters (LMS/RLS)", "empirical mode decomposition", "multitaper spectra"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Sum of 50 Hz and 120 Hz sinusoids (fs = 1 kHz, 2 s, Gaussian noise sd 0.5): FFT and Welch PSD recover both "
                 "frequencies within one frequency bin; a 4th-order Butterworth low-pass at 80 Hz removes the 120 Hz component "
                 "(> 20 dB attenuation); cross-correlation recovers a known 25-sample delay.")

    @algorithm("spectrum", inputs=SpectrumInputs, capabilities=["fft", "frequency_analysis", "amplitude_spectrum"],
               backend="numpy.fft", complexity="O(n log n)")
    def spectrum(self, p: SpectrumInputs, ctx) -> Out:
        """Windowed FFT amplitude/phase/power spectrum with a physical frequency axis and dominant frequency."""
        x = _x(p)
        n = x.size
        if p.detrend != "none":
            x = signal.detrend(x, type=p.detrend)
        w = signal.get_window(p.window, n)
        nfft = p.n_fft or n
        if p.one_sided:
            X = np.fft.rfft(x * w, nfft)
            f = np.fft.rfftfreq(nfft, 1 / p.sampling_rate)
            amp = np.abs(X) / w.sum()
            amp[1:] *= 2
            if nfft % 2 == 0:
                amp[-1] /= 2
        else:
            X = np.fft.fftshift(np.fft.fft(x * w, nfft))
            f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / p.sampling_rate))
            amp = np.abs(X) / w.sum()
        k = int(np.argmax(amp * (f != 0)))  # ignore the DC bin
        df = p.sampling_rate / nfft
        res = {**_meta(p, n), "frequencies_hz": f, "amplitude": amp, "phase_rad": np.angle(X), "power": amp**2,
               "frequency_resolution_hz": df, "dominant_frequency_hz": float(abs(f[k])), "dominant_frequency": float(abs(f[k])), "dominant_amplitude": float(amp[k]),
               "window": p.window, "amplitude_unit": p.unit, "note": "amplitude scaled so a pure sinusoid of amplitude A gives peak A (window coherent gain corrected)"}
        out = Out(res)
        out.uncertainty.append(UncertaintyEstimate(quantity="dominant_frequency_hz", estimate=float(abs(f[k])), std=df / np.sqrt(12),
                                                   kind="tolerance", source="numerical", method="FFT bin quantization",
                                                   interpretation="Frequency is resolved only to the bin width df = fs / n_fft."))
        fd, ad = downsample(f, amp, max_points=4000)
        out.visualizations.append(viz.line("Amplitude spectrum", fd.tolist(), {"|X(f)|": ad.tolist()}, "frequency (Hz)", f"amplitude [{p.unit}]"))
        return out

    @algorithm("power_spectral_density", inputs=PSDInputs, capabilities=["power_spectral_density", "welch", "periodogram"],
               backend="scipy.signal.welch / periodogram", complexity="O(n log nperseg)",
               assumptions=["Wide-sense stationary signal"])
    def power_spectral_density(self, p: PSDInputs, ctx) -> Out:
        """Welch-averaged or raw periodogram PSD with band power summary."""
        x = _x(p)
        if p.method == "welch":
            nper = min(p.nperseg or min(x.size, 256 if x.size < 4096 else 1024), x.size)
            f, P = signal.welch(x, p.sampling_rate, window=p.window, nperseg=nper, scaling=p.scaling)
            dof = 2 * (2 * x.size // nper - 1)
        else:
            f, P = signal.periodogram(x, p.sampling_rate, window=p.window, scaling=p.scaling)
            nper, dof = x.size, 2
        k = int(np.argmax(P[1:]) + 1) if P.size > 1 else 0
        total = float(np.trapezoid(P, f)) if p.scaling == "density" else float(P.sum())
        res = {**_meta(p, x.size), "frequencies_hz": f, "psd": P, "method": p.method, "nperseg": nper,
               "psd_unit": f"{p.unit}^2/Hz" if p.scaling == "density" else f"{p.unit}^2", "peak_frequency_hz": float(f[k]),
               "total_power": total, "variance_of_signal": float(np.var(x)), "approx_degrees_of_freedom": int(max(dof, 2)),
               "frequency_resolution_hz": float(f[1] - f[0]) if f.size > 1 else None}
        out = Out(res)
        if p.scaling == "density":
            out.check("parseval_power_matches_variance", abs(total - np.var(x)) <= 0.2 * max(np.var(x), 1e-300), {"psd_power": total, "var": float(np.var(x))},
                      severity="warning")
        fd, Pd = downsample(f, P, max_points=4000)
        out.visualizations.append(viz.line(f"PSD ({p.method})", fd.tolist(), {"log10 PSD": np.log10(np.maximum(Pd, 1e-300)).tolist()},
                                           "frequency (Hz)", "log10 PSD"))
        return out

    @algorithm("spectrogram", inputs=STFTInputs, capabilities=["stft", "spectrogram", "time_frequency_analysis"],
               backend="scipy.signal.spectrogram", complexity="O(n log nperseg)")
    def spectrogram(self, p: STFTInputs, ctx) -> Out:
        """Short-time Fourier transform magnitude spectrogram."""
        x = _x(p)
        nper = min(p.nperseg, x.size)
        nover = p.noverlap if p.noverlap is not None else nper // 2
        if nover >= nper:
            raise InputValidationError("noverlap must be < nperseg")
        f, t, S = signal.spectrogram(x, p.sampling_rate, window=p.window, nperseg=nper, noverlap=nover, mode="psd")
        ridge = f[np.argmax(S, axis=0)]
        tstep = max(1, S.shape[1] // 400)
        fstep = max(1, S.shape[0] // 256)
        Sd = 10 * np.log10(np.maximum(S[::fstep, ::tstep], 1e-300))
        out = Out({**_meta(p, x.size), "frequencies_hz": f[::fstep], "times_s": t[::tstep], "psd_db": Sd,
                   "dominant_frequency_over_time_hz": ridge, "times_full_s": t, "nperseg": nper, "noverlap": nover,
                   "time_resolution_s": (nper - nover) / p.sampling_rate, "frequency_resolution_hz": p.sampling_rate / nper,
                   "downsampled_for_output": tstep > 1 or fstep > 1})
        out.visualizations.append(viz.heatmap("Spectrogram (dB)", Sd.tolist(), np.round(t[::tstep], 4), np.round(f[::fstep], 3),
                                              colorscale="Viridis"))
        return out

    @algorithm("filter", inputs=FilterInputs, capabilities=["digital_filters", "filter_design", "frequency_response"],
               backend="scipy.signal (butter/cheby1/ellip SOS, firwin) + sosfiltfilt/filtfilt", complexity="O(n * order)",
               assumptions=["Zero-phase filtering is non-causal (uses future samples)"])
    def filter(self, p: FilterInputs, ctx) -> Out:
        """Design a digital filter, apply it (zero-phase by default) and report its frequency response."""
        x = _x(p)
        nyq = p.sampling_rate / 2
        cut = sorted(p.cutoff_hz)
        band = p.btype in ("bandpass", "bandstop")
        if band != (len(cut) == 2):
            raise InputValidationError(f"{p.btype} needs {'two' if band else 'one'} cutoff frequencies")
        if cut[0] <= 0 or cut[-1] >= nyq:
            raise InputValidationError(f"cutoffs must lie in (0, Nyquist = {nyq} Hz)")
        Wn = cut if band else cut[0]
        if p.design == "fir":
            ntaps = 2 * p.order * 8 + 1
            if ntaps * 3 >= x.size:
                ntaps = max(3, (x.size // 3) | 1)
            pass_zero = {"lowpass": True, "highpass": False, "bandpass": False, "bandstop": True}[p.btype]
            b = signal.firwin(ntaps, Wn, pass_zero=pass_zero, fs=p.sampling_rate)
            padlen = self._padlen(p, 3 * ntaps, x.size)
            y = (signal.filtfilt(b, [1.0], x, padtype=self._padtype(p), padlen=padlen) if p.zero_phase
                 else signal.lfilter(b, [1.0], x))
            settle = ntaps
            w, h = signal.freqz(b, worN=1024, fs=p.sampling_rate)
            design = {"taps": b, "n_taps": ntaps}
            stable = True
        else:
            if p.design == "butter":
                sos = signal.butter(p.order, Wn, btype=p.btype, fs=p.sampling_rate, output="sos")
            elif p.design == "cheby1":
                sos = signal.cheby1(p.order, p.ripple_db, Wn, btype=p.btype, fs=p.sampling_rate, output="sos")
            else:
                sos = signal.ellip(p.order, p.ripple_db, p.stopband_db, Wn, btype=p.btype, fs=p.sampling_rate, output="sos")
            padlen = self._padlen(p, 3 * (2 * sos.shape[0] + 1), x.size)
            y = (signal.sosfiltfilt(sos, x, padtype=self._padtype(p), padlen=padlen) if p.zero_phase
                 else signal.sosfilt(sos, x))
            settle = _settling_samples(sos)
            w, h = signal.sosfreqz(sos, worN=1024, fs=p.sampling_rate)
            z, pz, _ = signal.sos2zpk(sos)
            stable = bool(np.all(np.abs(pz) < 1))
            design = {"sos": sos, "poles": pz, "zeros": z}
        mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
        res = {**_meta(p, x.size), "filtered": y, "design": p.design, "btype": p.btype, "cutoff_hz": cut, "order": p.order,
               "zero_phase": p.zero_phase, "coefficients": design, "frequency_response": {"frequencies_hz": w, "magnitude_db": mag_db,
               "phase_rad": np.unwrap(np.angle(h))}, "effective_order": 2 * p.order if p.zero_phase else p.order}
        # Edge transients: the impulse response (envelope above 1e-3 of its peak) lasts `settle` samples. Within that
        # distance of an edge the output depends on what is assumed beyond the record (zero initial state for a
        # causal filter; the padding for a zero-phase one, which only approximates the unseen signal: a longer pad
        # does not fix a wrong extension). Farther in, the output does not depend on the edge treatment.
        affected = min(settle, x.size) if not p.zero_phase else min(settle, x.size // 2)
        res["edge_transient"] = {
            "impulse_response_samples": int(settle), "impulse_response_s": settle / p.sampling_rate,
            "padding": p.padding if p.zero_phase else "none (causal)", "padlen": padlen if p.zero_phase else 0,
            "ends": "both" if p.zero_phase else "start", "affected_samples_per_end": int(affected),
            "definition": "impulse-response envelope above 1e-3 of its peak; outside this many samples from an edge "
                          "the output does not depend on the edge treatment"}
        out = Out(res)
        out.check("filter_stable", stable, None)
        out.check("output_finite", bool(np.all(np.isfinite(y))), None)
        if affected > 0.05 * x.size:
            out.warnings.append(f"The filter's impulse response lasts {settle} samples ({settle / p.sampling_rate:.3g} s): "
                                f"about {affected} samples at {'each end' if p.zero_phase else 'the start'} carry edge "
                                "transients. Discard them, lengthen padlen, or use a longer record.")
        t = np.arange(x.size) / p.sampling_rate
        td, xd, yd = downsample(t, x, y, max_points=3000)
        out.visualizations.append(viz.line("Filtered signal", td.tolist(), {"input": xd.tolist(), "filtered": yd.tolist()}, "time (s)", p.unit or "value"))
        out.visualizations.append(viz.line("Frequency response", w.tolist(), {"|H| (dB)": mag_db.tolist()}, "frequency (Hz)", "dB"))
        return out

    @staticmethod
    def _padtype(p: FilterInputs) -> str | None:
        return None if p.padding == "none" else p.padding

    @staticmethod
    def _padlen(p: FilterInputs, default: int, n: int) -> int | None:
        if not p.zero_phase or p.padding == "none":
            return 0 if p.zero_phase else None
        want = default if p.padlen is None else p.padlen
        if want > n - 1:
            if p.padlen is not None:
                raise InputValidationError(f"padlen must be below the signal length ({n})")
            want = n - 1
        return want

    @algorithm("wavelet_dwt", inputs=DWTInputs, capabilities=["wavelet_transform", "multiresolution_analysis", "wavelet_denoising"],
               backend="PyWavelets wavedec/waverec", requires=["pywt"], complexity="O(n)",
               assumptions=["Denoising assumes additive white Gaussian noise (universal threshold, MAD noise estimate)"])
    def wavelet_dwt(self, p: DWTInputs, ctx) -> Out:
        """Multilevel DWT with per-level energies, perfect-reconstruction check and optional VisuShrink denoising."""
        import pywt

        x = _x(p)
        if p.wavelet not in pywt.wavelist(kind="discrete"):
            raise InputValidationError(f"unknown discrete wavelet '{p.wavelet}'")
        wav = pywt.Wavelet(p.wavelet)
        max_level = pywt.dwt_max_level(x.size, wav.dec_len)
        if max_level < 1:
            raise InputValidationError("signal too short for this wavelet")
        level = min(p.level or max_level, max_level)
        coeffs = pywt.wavedec(x, wav, level=level)
        rec = pywt.waverec(coeffs, wav)[: x.size]
        err = float(np.max(np.abs(rec - x)))
        energies = [float(np.sum(c**2)) for c in coeffs]
        tot = sum(energies)
        names = [f"A{level}"] + [f"D{level - i}" for i in range(level)]
        bands = {f"D{j}": [p.sampling_rate / 2 ** (j + 1), p.sampling_rate / 2**j] for j in range(1, level + 1)}
        bands[f"A{level}"] = [0.0, p.sampling_rate / 2 ** (level + 1)]
        res = {**_meta(p, x.size), "wavelet": p.wavelet, "level": level, "coefficient_names": names,
               "coefficients": {n: c for n, c in zip(names, coeffs, strict=True)} if x.size <= 200_000 else None,
               "energy": dict(zip(names, energies, strict=True)), "relative_energy": {n: e / tot if tot > 0 else 0 for n, e in zip(names, energies, strict=True)},
               "approximate_frequency_bands_hz": bands, "reconstruction_max_abs_error": err}
        out = Out(res)
        out.check("perfect_reconstruction", err < 1e-8 * max(1.0, np.abs(x).max()), err)
        if p.denoise:
            sigma = float(np.median(np.abs(coeffs[-1])) / 0.6745)
            thr = sigma * np.sqrt(2 * np.log(x.size))
            dc = [coeffs[0]] + [pywt.threshold(c, thr, mode=p.threshold_mode) for c in coeffs[1:]]
            den = pywt.waverec(dc, wav)[: x.size]
            res.update(denoised=den, noise_sigma_estimate=sigma, threshold=thr, threshold_rule="universal (VisuShrink)",
                       removed_rms=float(np.sqrt(np.mean((x - den) ** 2))))
            t = np.arange(x.size) / p.sampling_rate
            td, xd, dd = downsample(t, x, den, max_points=3000)
            out.visualizations.append(viz.line("Wavelet denoising", td.tolist(), {"input": xd.tolist(), "denoised": dd.tolist()}, "time (s)", p.unit or "value"))
        out.visualizations.append(viz.bar("Relative energy per level", names, [res["relative_energy"][n] for n in names], "fraction"))
        return out

    @algorithm("wavelet_cwt", inputs=CWTInputs, capabilities=["wavelet_transform", "time_frequency_analysis", "scalogram"],
               backend="PyWavelets cwt", requires=["pywt"], complexity="O(n_scales * n log n)")
    def wavelet_cwt(self, p: CWTInputs, ctx) -> Out:
        """Continuous wavelet transform scalogram on a log-spaced frequency grid."""
        import pywt

        x = _x(p)
        if x.size * p.n_scales > 20_000_000:
            raise InputValidationError("n_samples * n_scales exceeds 2e7")
        dt = 1 / p.sampling_rate
        fc = pywt.central_frequency(p.wavelet)
        fmax = p.max_freq_hz or p.sampling_rate / 4
        fmin = p.min_freq_hz or max(p.sampling_rate / x.size * 4, fmax / 500)
        if not 0 < fmin < fmax <= p.sampling_rate / 2:
            raise InputValidationError("need 0 < min_freq < max_freq <= Nyquist")
        freqs = np.geomspace(fmax, fmin, p.n_scales)
        scales = fc / (freqs * dt)
        coef, f_out = pywt.cwt(x, scales, p.wavelet, sampling_period=dt, method="fft")
        mag = np.abs(coef)
        tstep = max(1, x.size // 500)
        power = mag.mean(axis=1)
        out = Out({**_meta(p, x.size), "wavelet": p.wavelet, "frequencies_hz": f_out, "scales": scales,
                   "magnitude": mag[:, ::tstep], "time_step_s": tstep * dt, "mean_magnitude_per_frequency": power,
                   "dominant_frequency_hz": float(f_out[np.argmax(power)])})
        out.warnings.append("Edge regions (cone of influence) of the scalogram are affected by boundary effects.")
        out.visualizations.append(viz.heatmap("CWT scalogram |W|", mag[:, ::tstep].tolist(),
                                              np.round(np.arange(0, x.size, tstep) * dt, 4), np.round(f_out, 3), colorscale="Viridis"))
        return out

    @algorithm("peak_detection", inputs=PeakInputs, capabilities=["peak_detection"], backend="scipy.signal.find_peaks",
               complexity="O(n)")
    def peak_detection(self, p: PeakInputs, ctx) -> Out:
        """Find peaks (or troughs) with height/prominence/distance/width constraints."""
        x = _x(p)
        y = -x if p.invert else x
        kw = {}
        if p.height is not None:
            kw["height"] = -p.height if p.invert else p.height
        if p.distance_s is not None:
            kw["distance"] = max(1, int(round(p.distance_s * p.sampling_rate)))
        if p.width_s is not None:
            kw["width"] = p.width_s * p.sampling_rate
        kw["prominence"] = p.prominence if p.prominence is not None else 0
        idx, props = signal.find_peaks(y, **kw)
        t = idx / p.sampling_rate
        res = {**_meta(p, x.size), "indices": idx, "times_s": t, "values": x[idx], "prominences": props.get("prominences"),
               "n_peaks": int(idx.size)}
        if idx.size > 1:
            ibi = np.diff(t)
            res["inter_peak_interval_s"] = {"mean": float(ibi.mean()), "std": float(ibi.std(ddof=1)) if ibi.size > 1 else 0.0}
            res["mean_rate_hz"] = float(1 / ibi.mean())
        out = Out(res)
        tt = np.arange(x.size) / p.sampling_rate
        td, xd = downsample(tt, x, max_points=3000)
        fig = viz.line("Peaks", td.tolist(), {"signal": xd.tolist()}, "time (s)", p.unit or "value")
        fig["figure"]["data"].append({"type": "scatter", "mode": "markers", "name": "peaks", "x": t[:2000].tolist(), "y": x[idx][:2000].tolist()})
        out.visualizations.append(fig)
        return out

    @algorithm("cross_correlation", inputs=XCorrInputs, capabilities=["cross_correlation", "time_delay_estimation"],
               backend="scipy.signal.correlate (FFT)", complexity="O(n log n)",
               assumptions=["Both signals share the sampling rate; the delay is a pure shift"])
    def cross_correlation(self, p: XCorrInputs, ctx) -> Out:
        """Normalized cross-correlation and lag (delay of `other` relative to `signal`) with sub-sample refinement."""
        x = _x(p)
        y = as_array(p.other, "other", 1)
        xs = (x - x.mean()) / (x.std() or 1)
        ys = (y - y.mean()) / (y.std() or 1)
        c = signal.correlate(ys, xs, mode="full", method="fft") / np.sqrt(x.size * y.size)
        lags = signal.correlation_lags(y.size, x.size, mode="full")
        if p.max_lag_s is not None:
            m = np.abs(lags) <= p.max_lag_s * p.sampling_rate
            c, lags = c[m], lags[m]
        k = int(np.argmax(np.abs(c)))
        frac = 0.0
        if 0 < k < c.size - 1:
            a, b, d = np.abs(c[k - 1]), np.abs(c[k]), np.abs(c[k + 1])
            den = a - 2 * b + d
            frac = 0.5 * (a - d) / den if den != 0 else 0.0
        lag = lags[k] + frac
        res = {**_meta(p, x.size), "lag_samples": float(lag), "lag_s": float(lag / p.sampling_rate), "peak_correlation": float(c[k]),
               "sign": "positive" if c[k] > 0 else "negative", "lags_s": lags / p.sampling_rate, "correlation": c,
               "interpretation": "positive lag: `other` is delayed relative to `signal`"}
        out = Out(res)
        ld, cd = downsample(lags / p.sampling_rate, c, max_points=4000)
        out.visualizations.append(viz.line("Cross-correlation", ld.tolist(), {"rho": cd.tolist()}, "lag (s)", "normalized correlation"))
        return out

    @algorithm("hilbert", inputs=HilbertInputs, capabilities=["analytic_signal", "envelope", "instantaneous_frequency"],
               backend="scipy.signal.hilbert", complexity="O(n log n)",
               assumptions=["Instantaneous frequency is meaningful only for narrow-band (mono-component) signals"])
    def hilbert(self, p: HilbertInputs, ctx) -> Out:
        """Analytic signal: amplitude envelope, instantaneous phase and frequency."""
        x = _x(p)
        z = signal.hilbert(x - x.mean())
        env = np.abs(z)
        ph = np.unwrap(np.angle(z))
        inst_f = np.diff(ph) * p.sampling_rate / (2 * np.pi)
        out = Out({**_meta(p, x.size), "envelope": env, "instantaneous_phase_rad": ph, "instantaneous_frequency_hz": inst_f,
                   "median_instantaneous_frequency_hz": float(np.median(inst_f)), "mean_envelope": float(env.mean())})
        out.warnings.append("Envelope and instantaneous frequency are distorted near the signal edges (Gibbs effect).")
        t = np.arange(x.size) / p.sampling_rate
        td, xd, ed = downsample(t, x - x.mean(), env, max_points=3000)
        out.visualizations.append(viz.line("Hilbert envelope", td.tolist(), {"signal (demeaned)": xd.tolist(), "envelope": ed.tolist()}, "time (s)", p.unit or "value"))
        return out

    @algorithm("features", inputs=FeatureInputs, capabilities=["signal_features", "feature_extraction"], backend="numpy/scipy",
               complexity="O(n log n)")
    def features(self, p: FeatureInputs, ctx) -> Out:
        """Time- and frequency-domain summary features (RMS, crest factor, zero crossings, spectral centroid, ...)."""
        x = _x(p)
        xc = x - x.mean()
        rms = float(np.sqrt(np.mean(x**2)))
        zc = int(np.sum(np.signbit(xc[:-1]) != np.signbit(xc[1:])))
        f, P = signal.periodogram(x, p.sampling_rate, window="hann", detrend="constant")
        Pn = P / P.sum() if P.sum() > 0 else P
        centroid = float(np.sum(f * Pn))
        bw = float(np.sqrt(np.sum((f - centroid) ** 2 * Pn)))
        cum = np.cumsum(Pn)
        rolloff = float(f[np.searchsorted(cum, 0.85)]) if P.sum() > 0 else 0.0
        flat = float(np.exp(np.mean(np.log(P[1:] + 1e-300))) / (np.mean(P[1:]) + 1e-300)) if P.size > 1 else 0.0
        Pp = Pn[Pn > 0]
        sent = float(-np.sum(Pp * np.log2(Pp)) / np.log2(Pn.size)) if Pn.size > 1 else 0.0
        res = {**_meta(p, x.size), "mean": float(x.mean()), "std": float(x.std(ddof=1)), "rms": rms,
               "peak_to_peak": float(np.ptp(x)), "crest_factor": float(np.abs(x).max() / rms) if rms > 0 else None,
               "zero_crossings": zc, "zero_crossing_rate_hz": zc / (x.size / p.sampling_rate) / 2,
               "dominant_frequency_hz": float(f[np.argmax(P[1:]) + 1]) if P.size > 1 else 0.0,
               "spectral_centroid_hz": centroid, "spectral_bandwidth_hz": bw, "spectral_rolloff_85_hz": rolloff,
               "spectral_flatness": flat, "normalized_spectral_entropy": sent,
               "skewness": float(np.mean(xc**3) / (xc.std() ** 3 + 1e-300)), "kurtosis": float(np.mean(xc**4) / (xc.std() ** 4 + 1e-300))}
        res["notes"] = {"zero_crossing_rate_hz": "zero crossings of the demeaned signal / duration / 2 (equals frequency for a sinusoid)",
                        "units": f"amplitude features in [{p.unit}]"}
        return Out(res)

    @algorithm("lomb_scargle", inputs=LombScargleInputs,
               capabilities=["lomb_scargle", "unevenly_sampled_spectrum", "missing_data", "periodicity_detection"],
               backend="numpy generalised Lomb-Scargle (floating mean) + permutation false-alarm probability",
               complexity="O(n * n_freq * (n_bootstrap + 1))", deterministic=False,
               assumptions=["One sinusoid plus a constant at each trial frequency; noise exchangeable under permutation "
                            "(no serial correlation) for the false-alarm probability"])
    def lomb_scargle(self, p: LombScargleInputs, ctx) -> Out:
        """Periodogram of unevenly sampled or gappy data, with the best-fit sinusoid and a permutation false-alarm probability."""
        if len(p.times) != len(p.values):
            raise InputValidationError(f"times has {len(p.times)} entries for {len(p.values)} values")
        t = as_array(p.times, "times", 1)
        y = np.array([np.nan if v is None else v for v in p.values], dtype=float)
        keep = np.isfinite(y)
        if np.any(np.isinf(y)):
            raise InputValidationError("values must be finite or missing (null/NaN); infinity is not a sample")
        t, y = t[keep], y[keep]
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
        n = t.size
        if n < 4:
            raise InputValidationError(f"only {n} non-missing samples; at least 4 are needed")
        if np.unique(t).size < n:
            raise InputValidationError("duplicate sample times: average them first")
        if np.ptp(y) == 0:
            raise InputValidationError("constant signal: no periodicity to detect")
        span = float(t[-1] - t[0])
        f_min = p.f_min or 1.0 / span
        f_max = p.f_max or 0.5 * n / span
        if f_max <= f_min:
            raise InputValidationError(f"f_max ({f_max:g} Hz) must exceed f_min ({f_min:g} Hz)")
        f = np.arange(f_min, f_max, 1.0 / (p.oversampling * span))
        if f.size < 2 or f.size > 200_000 or n * f.size * (p.n_bootstrap + 1) > 2e9:
            raise InputValidationError(f"{f.size} frequencies x {n} samples x {p.n_bootstrap + 1} periodograms is "
                                       "outside the supported range; narrow the band or lower n_bootstrap")
        tc = t - t[0]
        P = _gls(tc, y, f)
        k = int(np.argmax(P))
        fb = float(f[k])
        X = np.c_[np.ones(n), np.cos(2 * np.pi * fb * tc), np.sin(2 * np.pi * fb * tc)]
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        amp, phase = float(np.hypot(coef[1], coef[2])), float(np.arctan2(-coef[2], coef[1]))
        res = {"frequencies_hz": f, "power": P, "power_normalisation": "R^2 of sinusoid + constant vs constant (0..1)",
               "best_frequency_hz": fb, "best_period_s": 1.0 / fb, "best_power": float(P[k]),
               "fit_at_best": {"offset": float(coef[0]), "amplitude": amp, "phase_rad": phase,
                               "model": "offset + amplitude * cos(2 pi f (t - t0) + phase)", "t0": float(t[0])},
               "n_used": n, "n_missing": int((~keep).sum()), "time_span_s": span, "f_min_hz": f_min, "f_max_hz": f_max,
               "unit": p.unit}
        out = Out(res)
        if p.n_bootstrap:
            rng = ctx.rng()
            ge = 0
            for b in range(p.n_bootstrap):
                if b % 20 == 0:
                    ctx.check_cancelled()
                    ctx.progress(b / p.n_bootstrap, "permutation false-alarm probability")
                ge += _gls(tc, rng.permutation(y), f).max() >= P[k]
            fap = (1 + ge) / (p.n_bootstrap + 1)
            out.outputs["false_alarm_probability"] = {"value": float(fap), "method": "permutation of values over "
                                                      "times, max over the same grid", "n_permutations": p.n_bootstrap,
                                                      "resolution": 1 / (p.n_bootstrap + 1)}
            out.check("peak_significant_at_0.01", fap <= 0.01, fap, severity="info")
        else:
            out.warnings.append("No false-alarm probability (n_bootstrap=0): a high peak alone is not evidence of "
                                "periodicity.")
        if res["n_missing"]:
            out.warnings.append(f"{res['n_missing']} missing samples dropped; the periodogram uses the {n} remaining.")
        fd, Pd = downsample(f, P, max_points=4000)
        out.visualizations.append(viz.line("Lomb-Scargle periodogram", fd.tolist(), {"power": Pd.tolist()},
                                           "frequency (Hz)", "normalised power"))
        return out

    @algorithm("resample", inputs=ResampleInputs, capabilities=["resampling", "decimation", "interpolation"],
               backend="scipy.signal.resample_poly / resample", complexity="O(n log n)",
               assumptions=["Polyphase resampling applies an anti-aliasing FIR filter; FFT resampling assumes periodicity"])
    def resample(self, p: ResampleInputs, ctx) -> Out:
        """Change the sampling rate with anti-aliasing (polyphase) or Fourier resampling."""
        x = _x(p)
        ratio = Fraction(p.target_rate / p.sampling_rate).limit_denominator(1000)
        n_new = int(round(x.size * p.target_rate / p.sampling_rate))
        if n_new < 2 or n_new > MAX_SAMPLES:
            raise InputValidationError(f"resampled length {n_new} out of range")
        if p.method == "polyphase":
            y = signal.resample_poly(x, ratio.numerator, ratio.denominator)
            actual = p.sampling_rate * ratio.numerator / ratio.denominator
        else:
            y = signal.resample(x, n_new)
            actual = p.sampling_rate * n_new / x.size
        out = Out({"resampled": y, "sampling_rate": actual, "original_sampling_rate": p.sampling_rate, "unit": p.unit,
                   "n_samples": int(y.size), "up": ratio.numerator, "down": ratio.denominator, "method": p.method,
                   "new_nyquist_hz": actual / 2})
        if abs(actual - p.target_rate) / p.target_rate > 1e-6:
            out.warnings.append(f"Rate ratio approximated: actual rate {actual:.6g} Hz instead of {p.target_rate} Hz.")
        if p.target_rate < p.sampling_rate:
            out.assumptions.append(f"Content above the new Nyquist frequency ({actual / 2:g} Hz) is removed or aliased.")
        return out
