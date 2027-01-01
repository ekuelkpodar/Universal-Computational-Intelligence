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
    assert r.status.value == "failed" and "signal[2]" in r.errors[0]  # the null's position is named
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


@pytest.mark.acceptance(engine="signal_processing", kind="reference",
                        reference="generalised Lomb-Scargle power equals the R^2 of an independent least-squares fit "
                                  "of offset + cos + sin at each frequency; a sinusoid sampled at random times with "
                                  "missing values is recovered (frequency within one grid step, amplitude within 3 standard errors "
                                  "plus grid loss; the fit equals an independent least-squares fit); "
                                  "the permutation false-alarm probability is small for that signal and not small "
                                  "for white noise")
def test_lomb_scargle_on_uneven_sampling_with_gaps(run):
    rng = np.random.default_rng(4)
    n = 120
    t = np.sort(rng.uniform(0, 60, n))
    f0, a0 = 0.23, 1.5
    y = 0.4 + a0 * np.cos(2 * np.pi * f0 * (t - t[0]) + 0.7) + 0.5 * rng.normal(size=n)
    values = y.tolist()
    for i in (5, 17, 40, 41, 42, 90):
        values[i] = None
    values[60] = float("nan")
    shuffled = rng.permutation(n)  # input order must not matter
    r = run(E, "lomb_scargle", seed=1, times=t[shuffled].tolist(), values=[values[i] for i in shuffled],
            n_bootstrap=199)
    o = r.outputs
    assert o["n_used"] == n - 7 and o["n_missing"] == 7
    step = o["frequencies_hz"][1] - o["frequencies_hz"][0]
    assert abs(o["best_frequency_hz"] - f0) <= step
    # amplitude: noise sd 0.5 with 113 samples gives SE ~ 0.5 * sqrt(2 / 113) = 0.067; allow 3 SE plus the loss
    # from evaluating at the nearest grid frequency rather than f0
    assert abs(o["fit_at_best"]["amplitude"] - a0) < 3 * 0.067 + 0.05
    assert o["false_alarm_probability"]["value"] == pytest.approx(1 / 200)  # no permutation reaches the peak
    assert any("7 missing samples" in w for w in r.warnings)

    keep = np.array([v is not None and np.isfinite(v) for v in values])
    tk, yk = t[keep] - t[keep][0], y[keep]
    for j in (0, len(o["frequencies_hz"]) // 3, int(np.argmax(o["power"]))):
        fj = o["frequencies_hz"][j]
        X = np.c_[np.ones(tk.size), np.cos(2 * np.pi * fj * tk), np.sin(2 * np.pi * fj * tk)]
        resid = yk - X @ np.linalg.lstsq(X, yk, rcond=None)[0]
        r2 = 1 - resid @ resid / np.sum((yk - yk.mean()) ** 2)
        assert o["power"][j] == pytest.approx(r2, abs=1e-10)
    fb = o["best_frequency_hz"]  # the reported sinusoid is the least-squares fit at the reported frequency
    X = np.c_[np.ones(tk.size), np.cos(2 * np.pi * fb * tk), np.sin(2 * np.pi * fb * tk)]
    b0, b1, b2 = np.linalg.lstsq(X, yk, rcond=None)[0]
    assert o["fit_at_best"]["amplitude"] == pytest.approx(np.hypot(b1, b2), abs=1e-10)
    assert o["fit_at_best"]["offset"] == pytest.approx(b0, abs=1e-10)

    noise = run(E, "lomb_scargle", seed=2, times=t.tolist(), values=rng.normal(size=n).tolist(), n_bootstrap=199)
    assert noise.outputs["false_alarm_probability"]["value"] > 0.05

    for bad, why in (({"values": [1.0, 2.0, 3.0, 4.0, 5.0]}, "entries for"), ({"values": [1.0] * n}, "constant signal"),
                     ({"values": [1.0, 2.0, None, None] + [None] * (n - 4)}, "at least 4"),
                     ({"f_min": 1.0, "f_max": 0.5}, "must exceed")):
        kw = {"times": t.tolist(), "values": y.tolist(), **bad}
        res = run(E, "lomb_scargle", expect_success=False, **kw)
        assert res.status.value == "failed" and why in res.errors[0], (bad, res.errors)


@pytest.mark.acceptance(engine="signal_processing", kind="edge",
                        reference="edge transients last as long as the impulse response: outside the reported "
                                  "affected samples the zero-phase output must not depend on the padding (odd, even, "
                                  "constant, none, any padlen), while inside it does; a causal filter's step response "
                                  "settles within the same span; the span scales as 1/cutoff and grows with order")
def test_filter_edge_transients_and_padding(run):
    fs = 1000.0
    t = np.arange(4000) / fs
    x = (np.sin(2 * np.pi * 2 * t) + 1.0 + 0.3 * np.random.default_rng(0).normal(size=t.size)).tolist()
    base = dict(signal=x, sampling_rate=fs, cutoff_hz=[10.0], order=4)
    ref = run("signal_processing", "filter", **base)
    a = ref.outputs["edge_transient"]["affected_samples_per_end"]
    assert ref.outputs["edge_transient"]["ends"] == "both" and 100 < a < 1000
    y0 = np.asarray(ref.outputs["filtered"])
    edge_diffs = []
    for pad, padlen in (("odd", 2000), ("even", None), ("constant", 500), ("none", None)):
        y = np.asarray(run("signal_processing", "filter", padding=pad, padlen=padlen, **base).outputs["filtered"])
        d = np.abs(y - y0)
        # interior independent of the edge treatment, up to the 1e-3 envelope that defines the span (applied twice
        # by forward-backward filtering): measured 1.5e-3 to 5.7e-3 of the edge difference
        assert d[a:-a].max() < 1e-2 * d[:a].max() + 1e-12, (pad, d[a:-a].max(), d[:a].max())
        edge_diffs.append(max(d[:a].max(), d[-a:].max()))
    assert min(edge_diffs) > 0.01  # the edges do depend on the extension: there is no "correct" padding

    step = run("signal_processing", "filter", signal=[1.0] * 4000, sampling_rate=fs, cutoff_hz=[10.0], order=4,
               zero_phase=False).outputs
    s = np.asarray(step["filtered"])
    a_c = step["edge_transient"]["affected_samples_per_end"]
    assert step["edge_transient"]["ends"] == "start"
    assert np.abs(1 - s[:a_c]).max() > 0.5 and np.abs(1 - s[a_c:]).max() < 2e-3  # settled after the span

    spans = {c: run("signal_processing", "filter", **{**base, "cutoff_hz": [c]}).outputs["edge_transient"]
             ["impulse_response_samples"] for c in (5.0, 10.0, 20.0)}
    assert spans[5.0] / spans[10.0] == pytest.approx(2, rel=0.1) and spans[10.0] / spans[20.0] == pytest.approx(2, rel=0.1)
    orders = [run("signal_processing", "filter", **{**base, "order": o}).outputs["edge_transient"]
              ["impulse_response_samples"] for o in (2, 4, 8)]
    assert orders[0] < orders[1] < orders[2]
    short = run("signal_processing", "filter", **{**base, "signal": x[:3000], "cutoff_hz": [0.5]})
    assert any("edge transients" in w for w in short.warnings)
    bad = run("signal_processing", "filter", expect_success=False, padlen=10_000, **base)
    assert bad.status.value == "failed" and "padlen" in bad.errors[0]
