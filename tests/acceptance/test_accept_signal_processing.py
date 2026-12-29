"""Acceptance tests for signal processing: planted-frequency recovery under noise and missing observations, aliasing
and boundary (leakage / edge) effects."""

import numpy as np
import pytest

E = "signal_processing"
FS = 1000.0


def _local_peaks(f, a, k):
    """Frequencies of the k largest local maxima of an amplitude spectrum (independent peak picking)."""
    f, a = np.asarray(f), np.asarray(a)
    idx = np.where((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1
    return np.sort(f[idx[np.argsort(a[idx])[::-1][:k]]])


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="three planted tones (known frequencies and amplitudes) in N(0,1) noise, with and without "
                                  "15% missing samples filled by linear interpolation in the test")
def test_planted_frequencies_recovered_under_noise_and_gaps(run):
    rng = np.random.default_rng(11)
    t = np.arange(0, 4, 1 / FS)
    planted = np.array([37.3, 112.9, 241.6])
    amps = np.array([1.0, 0.7, 0.5])
    clean = sum(a * np.sin(2 * np.pi * f * t + ph) for f, a, ph in zip(planted, amps, rng.uniform(0, 2 * np.pi, 3), strict=True))
    x = clean + rng.normal(0, 1.0, t.size)
    # missing observations: the engine requires uniform sampling without gaps, so gaps are imputed here
    keep = np.sort(rng.choice(t.size, int(0.85 * t.size), replace=False))
    x_gap = np.interp(t, t[keep], x[keep])
    for sig in (x, x_gap):
        s = run(E, "spectrum", signal=sig.tolist(), sampling_rate=FS, n_fft=4 * t.size).outputs
        df = s["frequency_resolution_hz"]
        assert df == pytest.approx(FS / (4 * t.size))
        # hann main lobe half-width is 2 bins of the unpadded FFT (= 8 padded bins); peaks must be within half a raw bin
        assert np.allclose(_local_peaks(s["frequencies_hz"], s["amplitude"], 3), planted, atol=0.5 * FS / t.size)
        assert abs(s["dominant_frequency_hz"] - planted[0]) <= 0.5 * FS / t.size
    # amplitudes: for white noise sd sigma the Hann-windowed amplitude estimate has noise sd
    # 2 sigma sqrt(sum w^2) / sum w = 2 sigma sqrt(1.5 / N) = 0.039 for N = 4000; 0.125 (25% of the weakest tone,
    # 3.2 noise sd) bounds the error; zero padding (4x) keeps the scalloping loss below 1%.
    s = run(E, "spectrum", signal=x.tolist(), sampling_rate=FS, n_fft=4 * t.size).outputs
    f, a = np.array(s["frequencies_hz"]), np.array(s["amplitude"])
    for fp, ap in zip(planted, amps, strict=True):
        assert a[np.abs(f - fp) < 0.5].max() == pytest.approx(ap, abs=0.125)
    # Welch PSD on the gapped signal still peaks at the strongest tone
    w = run(E, "power_spectral_density", signal=x_gap.tolist(), sampling_rate=FS, nperseg=1024).outputs
    assert abs(w["peak_frequency_hz"] - planted[0]) <= w["frequency_resolution_hz"]


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="alias frequency |f - round(f/fs) fs|; naive decimation x[::4] aliases 300 Hz to 50 Hz "
                                  "(computed with numpy FFT) while anti-aliased resampling suppresses it")
def test_aliasing_of_undersampled_tones(run):
    t = np.arange(2000) / FS
    for f0 in (700.0, 1250.0, 1900.0):
        alias = abs(f0 - round(f0 / FS) * FS)  # 300, 250, 100 Hz
        s = run(E, "spectrum", signal=np.sin(2 * np.pi * f0 * t).tolist(), sampling_rate=FS).outputs
        assert s["dominant_frequency_hz"] == pytest.approx(alias, abs=s["frequency_resolution_hz"])
        assert s["dominant_amplitude"] == pytest.approx(1.0, abs=1e-6)  # integer number of cycles: no scalloping
    x = np.sin(2 * np.pi * 300 * t)
    naive = x[::4]  # 250 Hz without filtering
    spec = np.abs(np.fft.rfft(naive)) / naive.size * 2
    assert np.fft.rfftfreq(naive.size, 1 / 250)[np.argmax(spec)] == pytest.approx(50.0)
    assert spec.max() == pytest.approx(1.0, abs=1e-9)
    for method in ("polyphase", "fft"):
        r = run(E, "resample", signal=x.tolist(), sampling_rate=FS, target_rate=250, method=method)
        y = np.array(r.outputs["resampled"])
        assert r.outputs["sampling_rate"] == 250 and r.outputs["new_nyquist_hz"] == 125
        assert np.abs(y[50:-50]).max() < 1e-3  # the 300 Hz tone is removed, not folded to 50 Hz
        assert any("new Nyquist" in a for a in r.assumptions)


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="scalloping loss at a half-bin offset: boxcar 2/pi, Hann 1/(pi*0.5*(1-0.25)) = 0.8488; "
                                  "flat-top < 0.5% amplitude error; boxcar 1/(pi k) sidelobes 3 decades above Hann at 100 bins")
def test_boundary_effects_spectral_leakage_and_windows(run):
    n = 2000
    t = np.arange(n) / FS
    df = FS / n
    x = np.sin(2 * np.pi * (50 + 0.5 * df) * t)  # 100.5 cycles: discontinuity at the record boundary
    res = {w: run(E, "spectrum", signal=x.tolist(), sampling_rate=FS, window=w).outputs for w in ("boxcar", "hann", "flattop")}
    assert res["boxcar"]["dominant_amplitude"] == pytest.approx(2 / np.pi, abs=5e-3)
    assert res["hann"]["dominant_amplitude"] == pytest.approx(1 / (np.pi * 0.5 * (1 - 0.25)), abs=2e-3)
    assert res["flattop"]["dominant_amplitude"] == pytest.approx(1.0, abs=5e-3)
    f = np.array(res["boxcar"]["frequencies_hz"])
    far = np.abs(f - 100.25) < 0.3  # ~100 bins away from the tone
    leak_box, leak_hann = np.array(res["boxcar"]["amplitude"])[far].max(), np.array(res["hann"]["amplitude"])[far].max()
    # rectangular sidelobes decay as 1/(pi k): the bins at k = 99.5 / 100.5 from the tone receive 1/(pi k) from the
    # tone and 1/(pi k') (k' ~ 300) from its negative-frequency image, with either sign
    lo, hi = 1 / (np.pi * 100.5) - 1 / (np.pi * 299.5), 1 / (np.pi * 99.5) + 1 / (np.pi * 300.5)
    assert lo < leak_box < hi
    assert leak_hann < 1e-3 * leak_box
    # whole-cycle record: window choice is irrelevant to the peak amplitude (coherent gain corrected)
    xi = np.sin(2 * np.pi * 50 * t)
    for w in ("boxcar", "hann", "hamming", "blackman"):
        assert run(E, "spectrum", signal=xi.tolist(), sampling_rate=FS, window=w).outputs["dominant_amplitude"] == pytest.approx(1, abs=1e-9)


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="missing values (NaN / null) and too-short signals rejected; Nyquist cutoff rejected; "
                                  "edge-effect warnings for analytic signal and CWT; constant signal has no spectral peak")
def test_missing_values_boundaries_and_degenerate_signals(run):
    r = run(E, "spectrum", expect_success=False, signal=[1.0, 2.0, float("nan"), 4.0, 5.0], sampling_rate=FS)
    assert r.status.value == "failed" and "NaN" in r.errors[0]
    r = run(E, "spectrum", expect_success=False, signal=[1.0, 2.0, None, 4.0, 5.0], sampling_rate=FS)
    assert r.status.value == "failed" and "signal.2" in r.errors[0]
    r = run(E, "spectrum", expect_success=False, signal=[1.0, 2.0, 3.0], sampling_rate=FS)
    assert "at least 4" in r.errors[0]
    r = run(E, "filter", expect_success=False, signal=np.zeros(100).tolist(), sampling_rate=FS, cutoff_hz=[FS / 2])
    assert "Nyquist" in r.errors[0]
    t = np.arange(1000) / FS
    h = run(E, "hilbert", signal=np.sin(2 * np.pi * 20.25 * t).tolist(), sampling_rate=FS)  # non-integer cycles
    assert any("edges" in w for w in h.warnings)
    env = np.array(h.outputs["envelope"])
    edge_err = max(np.abs(env[:20] - 1).max(), np.abs(env[-20:] - 1).max())
    assert np.abs(env[250:-250] - 1).max() < 0.02 and edge_err > 3 * np.abs(env[250:-250] - 1).max()  # edges distorted
    c = run(E, "wavelet_cwt", signal=np.sin(2 * np.pi * 20 * t).tolist(), sampling_rate=FS, n_scales=16)
    assert any("cone of influence" in w for w in c.warnings)
    const = run(E, "spectrum", signal=[3.0] * 64, sampling_rate=FS).outputs
    assert const["dominant_amplitude"] == pytest.approx(0, abs=1e-12)
