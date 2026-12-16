import numpy as np

FS = 1000.0
T = np.arange(0, 2, 1 / FS)
_rng = np.random.default_rng(0)
SIG = np.sin(2 * np.pi * 50 * T) + 0.5 * np.sin(2 * np.pi * 120 * T) + _rng.normal(0, 0.5, T.size)


def _peaks(f, a):
    f, a = np.array(f), np.array(a)
    lo, hi = f < 90, f >= 90
    return [f[lo][np.argmax(a[lo])], f[hi][np.argmax(a[hi])]]


def test_frequency_recovery_benchmark(run):
    s = run("signal_processing", "spectrum", signal=SIG.tolist(), sampling_rate=FS, unit="V").outputs
    df = s["frequency_resolution_hz"]
    assert np.allclose(_peaks(s["frequencies_hz"], s["amplitude"]), [50, 120], atol=df)
    assert abs(s["dominant_frequency_hz"] - 50) <= df and abs(s["dominant_amplitude"] - 1) < 0.1
    assert s["sampling_rate"] == FS and s["unit"] == "V"
    w = run("signal_processing", "power_spectral_density", signal=SIG.tolist(), sampling_rate=FS).outputs
    assert abs(w["peak_frequency_hz"] - 50) <= w["frequency_resolution_hz"]
    assert abs(w["total_power"] - np.var(SIG)) / np.var(SIG) < 0.1


def test_lowpass_removes_high_component(run):
    for design in ["butter", "cheby1", "ellip", "fir"]:
        r = run("signal_processing", "filter", signal=SIG.tolist(), sampling_rate=FS, cutoff_hz=[80], design=design)
        y = np.array(r.outputs["filtered"])
        spec = np.abs(np.fft.rfft(y)) / y.size
        f = np.fft.rfftfreq(y.size, 1 / FS)
        a120 = spec[np.argmin(np.abs(f - 120))]
        a50 = spec[np.argmin(np.abs(f - 50))]
        assert 20 * np.log10(a50 / a120) > 20, design
        assert r.validation.state.value == "passed"
    bp = run("signal_processing", "filter", signal=SIG.tolist(), sampling_rate=FS, cutoff_hz=[100, 140], btype="bandpass").outputs
    assert len(bp["filtered"]) == SIG.size


def test_wavelets(run):
    clean = np.sin(2 * np.pi * 5 * T)
    noisy = clean + _rng.normal(0, 0.3, T.size)
    d = run("signal_processing", "wavelet_dwt", signal=noisy.tolist(), sampling_rate=FS, level=5, denoise=True).outputs
    assert d["reconstruction_max_abs_error"] < 1e-9
    assert np.sqrt(np.mean((np.array(d["denoised"]) - clean) ** 2)) < 0.5 * np.sqrt(np.mean((noisy - clean) ** 2))
    c = run("signal_processing", "wavelet_cwt", signal=SIG[:1000].tolist(), sampling_rate=FS, n_scales=48).outputs
    assert abs(c["dominant_frequency_hz"] - 50) < 8


def test_peaks_xcorr_hilbert_features_resample(run):
    pk = run("signal_processing", "peak_detection", signal=np.sin(2 * np.pi * 5 * T).tolist(), sampling_rate=FS, height=0.5).outputs
    assert pk["n_peaks"] == 10 and abs(pk["mean_rate_hz"] - 5) < 1e-6
    x = _rng.normal(size=2000)
    y = np.roll(x, 25)
    xc = run("signal_processing", "cross_correlation", signal=x.tolist(), other=y.tolist(), sampling_rate=FS).outputs
    assert abs(xc["lag_samples"] - 25) < 0.5 and abs(xc["lag_s"] - 0.025) < 1e-3
    am = (1 + 0.5 * np.cos(2 * np.pi * 2 * T)) * np.sin(2 * np.pi * 100 * T)
    h = run("signal_processing", "hilbert", signal=am.tolist(), sampling_rate=FS).outputs
    env = np.array(h["envelope"])[100:-100]
    assert np.max(np.abs(env - (1 + 0.5 * np.cos(2 * np.pi * 2 * T))[100:-100])) < 0.05
    assert abs(h["median_instantaneous_frequency_hz"] - 100) < 0.5
    f = run("signal_processing", "features", signal=np.sin(2 * np.pi * 10 * T).tolist(), sampling_rate=FS).outputs
    assert abs(f["rms"] - 1 / np.sqrt(2)) < 1e-3 and abs(f["zero_crossing_rate_hz"] - 10) < 0.5
    rs = run("signal_processing", "resample", signal=SIG.tolist(), sampling_rate=FS, target_rate=250).outputs
    assert rs["n_samples"] == 500 and rs["sampling_rate"] == 250
    sg = run("signal_processing", "spectrogram", signal=SIG.tolist(), sampling_rate=FS).outputs
    assert abs(np.median(sg["dominant_frequency_over_time_hz"]) - 50) < 5


def test_invalid_inputs(run):
    bad = run("signal_processing", "filter", expect_success=False, signal=SIG.tolist(), sampling_rate=FS, cutoff_hz=[600])
    assert bad.status.value == "failed" and "Nyquist" in bad.errors[0]
    bad2 = run("signal_processing", "spectrum", expect_success=False, signal=[1, 2, float("nan"), 4, 5], sampling_rate=FS)
    assert bad2.status.value == "failed"
