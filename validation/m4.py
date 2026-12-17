"""M4 competition: score the forecasting engine against the organisers' published results and forecasts.

Reference (Makridakis, Spiliotis & Assimakopoulos, *International Journal of Forecasting* 34:802 (2018) and 36:54
(2020)): 100,000 series in six frequencies, each with a fixed horizon, and eight statistical benchmarks whose
definitions the organisers published as R code (``Benchmarks and Evaluation.R``), whose accuracy they published in
``Evaluation and Ranks.xlsx`` and whose forecasts they published per series. All of it is read from the organisers'
repository at a pinned commit (``scripts/fetch_m4.py``; no licence stated, so not committed).

Three levels of check:

1. Naive and seasonal naive on all 100,000 series through the engine's ``baselines``, scored with the engine's own
   ``forecast_metrics``. These benchmarks are deterministic, so the published sMAPE and MASE (three decimals) must
   be reproduced exactly, and so must the per-series forecasts and the Naive 95% interval scores (MSIS, ACD).
2. Naive2, SES, Holt and Damped need the organisers' seasonal adjustment (a 90% autocorrelation test for
   seasonality, then classical multiplicative decomposition). ``deseasonalise`` ports it from their R code; the port
   is checked by reproducing their Naive2 forecasts. SES, Holt and Damped then come from the engine's
   ``exponential_smoothing`` and are compared, series by series, with the organisers' forecasts (R ``forecast``).
3. The engine's own ETS and ARIMA, as a user would call them, against the organisers' automatic ``ets`` and
   ``auto.arima`` forecasts on the same series. These are different procedures; the comparison measures the gap.

Levels 2 and 3 run on a fixed stratified sample (``SAMPLE`` series per frequency, seed 0).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import subprocess  # nosec B404: bsdtar on a cached, hash-checked archive, fixed arguments
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent / "reference_data" / "m4"
CACHE = ROOT / "cache"
FREQS = ("Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly")
COUNTS = {"Yearly": 23000, "Quarterly": 24000, "Monthly": 48000, "Weekly": 359, "Daily": 4227, "Hourly": 414}
SAMPLE = 300  # series per frequency for levels 2 and 3
SAMPLE_ARIMA = 50
# The organisers' statistical benchmarks; the workbook also ranks numbered submissions and carries notes
BENCHMARKS = ("Naive", "sNaive", "Naive2", "SES", "Holt", "Damped", "Theta", "Com", "ETS", "ARIMA")
Z95 = 1.959963984540054


# --------------------------------------------------------------------------- files
def manifest() -> dict[str, Any]:
    return json.loads((ROOT / "MANIFEST.json").read_text())


def _path(rel: str) -> Path:
    return CACHE / manifest()["files"][rel]["cached_as"]


def missing_or_changed() -> dict[str, str]:
    bad = {}
    for rel, meta in manifest()["files"].items():
        path = CACHE / meta["cached_as"]
        if not path.exists():
            bad[rel] = "not fetched"
        elif hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            bad[rel] = "sha256 mismatch"
    return bad


def bsdtar_available() -> bool:
    return shutil.which("bsdtar") is not None


def _rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text)))


def series(freq: str, split: str) -> dict[str, np.ndarray]:
    """``split`` is "train" or "test"; values in file order, trailing blanks dropped."""
    rows = _rows(_path(f"Dataset/{'Train' if split == 'train' else 'Test'}/{freq}-{split}.csv").read_text())
    out = {r[0]: np.array([float(v) for v in r[1:] if v != ""]) for r in rows[1:]}
    if len(out) != COUNTS[freq]:
        raise ValueError(f"{freq}-{split}: {len(out)} series, expected {COUNTS[freq]}")
    return out


def info() -> dict[str, dict[str, Any]]:
    rows = _rows(_path("Dataset/M4-info.csv").read_text())
    head = rows[0]
    return {r[0]: {"category": r[head.index("category")], "m": int(r[head.index("Frequency")]),
                   "h": int(r[head.index("Horizon")]), "freq": r[head.index("SP")]} for r in rows[1:]}


def official_forecasts(method: str) -> dict[str, np.ndarray]:
    """The organisers' point forecasts of a benchmark, read from the RAR archive without extracting it."""
    arc = _path(f"Point Forecasts/submission-{method}.rar")
    member = f"submission-{method}.csv"
    proc = subprocess.run(["bsdtar", "-xOf", str(arc), member], capture_output=True, check=True, timeout=300)  # nosec B603 B607
    rows = _rows(proc.stdout.decode("ascii"))
    return {r[0]: np.array([float(v) for v in r[1:] if v not in ("", "NA")]) for r in rows[1:]}


def published() -> dict[str, dict[str, dict[str, float]]]:
    """Point-forecast (sMAPE, MASE, OWA) and interval (MSIS, ACD) scores per method and frequency, from the
    organisers' results workbook. Parsed with defusedxml; no spreadsheet library needed."""
    import defusedxml.ElementTree as ET

    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    z = zipfile.ZipFile(_path("Evaluation and Ranks.xlsx"))
    strings = ["".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t"))
               for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    sheets = {s.get("name"): "xl/" + rels[s.get(f"{{{ns['r']}}}id")].lstrip("/").removeprefix("xl/")
              for s in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", ns)}

    def table(name):
        rows = []
        for row in ET.fromstring(z.read(sheets[name])).iter(f"{{{ns['m']}}}row"):
            vals = []
            for c in row.findall("m:c", ns):
                v = c.find("m:v", ns)
                vals.append(None if v is None else strings[int(v.text)] if c.get("t") == "s" else v.text)
            rows.append(vals)
        return rows

    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, metrics in (("Point Forecasts-Frequency", ("sMAPE", "MASE", "OWA")),
                          ("Prediction Intervals-Frequency", ("MSIS", "ACD"))):
        rows = table(name)
        cols = rows[1][1:8]  # Yearly ... Hourly, Total
        for r in rows[2:]:
            if not r or r[0] not in BENCHMARKS or r[0] in out and metrics[0] in out[r[0]]:
                continue
            d = out.setdefault(r[0], {})
            for k, metric in enumerate(metrics):
                vals = r[1 + 7 * k: 8 + 7 * k]
                if len(vals) == 7 and all(v not in (None, "#N/A") for v in vals):
                    d[metric] = {c: float(v) for c, v in zip(cols, vals, strict=True)}
    return out


# --------------------------------------------------------------------------- the organisers' definitions
def smape(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    return 200 * np.abs(y - f) / (np.abs(y) + np.abs(f))


def mase_scale(x: np.ndarray, m: int) -> float:
    return float(np.mean(np.abs(x[m:] - x[:-m])))


def msis(x: np.ndarray, y: np.ndarray, lo: np.ndarray, hi: np.ndarray, m: int, a: float = 0.05) -> float:
    pen = (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
    return float(np.mean(pen) / mase_scale(x, m))


def _acf(x: np.ndarray, nlags: int) -> np.ndarray:
    """R's acf(): demeaned, autocovariances divided by n, lags 1..nlags."""
    d = x - x.mean()
    c0 = d @ d / len(x)
    return np.array([(d[: len(x) - k] @ d[k:]) / len(x) / c0 for k in range(1, nlags + 1)])


def seasonality_test(x: np.ndarray, m: int) -> bool:
    """SeasonalityTest from 'Benchmarks and Evaluation.R': |r_m| above the 90% one-sided limit, using R's default
    acf lag.max = floor(10 log10 n) (so the test is false whenever that is below m, as it is in R)."""
    n = len(x)
    if n < 3 * m:
        return False
    lag_max = min(int(np.floor(10 * np.log10(n))), n - 1)
    if lag_max < m:
        return False
    r = _acf(x, lag_max)
    clim = 1.645 / np.sqrt(n) * np.sqrt(np.cumsum(np.concatenate([[1.0], 2 * r**2])))
    return bool(abs(r[m - 1]) > clim[m - 1])


def decompose_multiplicative(x: np.ndarray, m: int) -> np.ndarray:
    """Seasonal component of R's decompose(type = "multiplicative") for a series starting at cycle position 1."""
    n = len(x)
    w = np.r_[0.5, np.ones(m - 1), 0.5] / m if m % 2 == 0 else np.ones(m) / m
    o = len(w) // 2
    trend = np.full(n, np.nan)
    for t in range(o, n - (len(w) - 1 - o)):
        trend[t] = w @ x[t - o: t - o + len(w)]
    ratio = x / trend
    fig = np.array([np.nanmean(ratio[i::m]) for i in range(m)])
    fig = fig / fig.mean()
    return np.resize(fig, n)


def deseasonalise(x: np.ndarray, m: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(seasonally adjusted series, seasonal indices for the h forecast steps), as in the organisers' Benchmarks()."""
    if m > 1 and seasonality_test(x, m):
        s = decompose_multiplicative(x, m)
        return x / s, np.resize(s[-m:], h)
    return x, np.ones(h)


# --------------------------------------------------------------------------- engine runs
def _call(engine, algorithm: str, inputs: dict[str, Any]):
    from ucip.core.schemas import EngineRequest

    return engine.execute(EngineRequest(engine_id="forecasting", algorithm_id=algorithm, inputs=inputs))


def run_naive(registry, freq: str) -> dict[str, Any]:
    """Level 1 for one frequency: engine baselines on every series, scored with the engine's forecast_metrics."""
    from ucip.engines.forecasting import forecast_metrics

    eng = registry.get("forecasting")
    meta = info()
    train, test = series(freq, "train"), series(freq, "test")
    off = {k: official_forecasts(k) for k in ("Naive", "sNaive")} if bsdtar_available() else {}
    acc = {"Naive": [], "sNaive": []}
    sm_check, pi, fc_diff, failed = 0.0, [], 0.0, []
    t0 = time.perf_counter()
    for sid, x in train.items():
        m, h, y = meta[sid]["m"], meta[sid]["h"], test[sid]
        r = _call(eng, "baselines", {"y": x.tolist(), "horizon": h, "season_length": m, "level": 0.95})
        if r.status.value != "succeeded":
            failed.append(sid)
            continue
        b = r.outputs["baselines"]
        fc = {"Naive": np.asarray(b["naive"]["mean"]),
              # the organisers' sNaive equals Naive when the frequency is 1; the engine omits it there
              "sNaive": np.asarray(b["seasonal_naive"]["mean"]) if m > 1 else np.asarray(b["naive"]["mean"])}
        for k, f in fc.items():
            met = forecast_metrics(y, f, x, m)
            acc[k].append((met["sMAPE"], met["MASE"]))
            sm_check = max(sm_check, abs(met["sMAPE"] - smape(y, f).mean()),
                           abs(met["MASE"] - np.mean(np.abs(y - f)) / mase_scale(x, m)))
            if off:
                fc_diff = max(fc_diff, float(np.max(np.abs(f - off[k][sid]) / np.maximum(np.abs(off[k][sid]), 1))))
        lo, hi = np.asarray(b["naive"]["lower"]), np.asarray(b["naive"]["upper"])
        pi.append((msis(x, y, lo, hi, m), float(np.mean((y >= lo) & (y <= hi)))))
    a = {k: np.array(v) for k, v in acc.items()}
    p = np.array(pi)
    return {"freq": freq, "n": len(train), "failed": failed, "seconds": time.perf_counter() - t0,
            "sMAPE": {k: float(v[:, 0].mean()) for k, v in a.items()},
            "MASE": {k: float(v[:, 1].mean()) for k, v in a.items()},
            "naive_MSIS": float(p[:, 0].mean()), "naive_coverage": float(p[:, 1].mean()),
            "metric_vs_definition": sm_check, "max_rel_diff_official": fc_diff if off else None}


def sample_ids(freq: str, k: int = SAMPLE, seed: int = 0) -> list[str]:
    """The first k of a fixed random permutation, so smaller samples are subsets of larger ones."""
    ids = sorted(series(freq, "train"), key=lambda s: int(s[1:]))
    perm = np.random.default_rng(seed).permutation(len(ids))[:k]
    return sorted((ids[i] for i in perm), key=lambda s: int(s[1:]))


def run_sample(registry, freq: str, official: dict[str, dict[str, np.ndarray]], k: int = SAMPLE,
               k_arima: int = SAMPLE_ARIMA) -> dict[str, Any]:
    """Levels 2 and 3 for one frequency on the fixed sample. ``official``: method -> series id -> forecast.
    ARIMA runs on the first ``k_arima`` series of the same permutation (it is the slow one)."""
    eng = registry.get("forecasting")
    meta = info()
    train, test = series(freq, "train"), series(freq, "test")
    ids = sample_ids(freq, k)
    arima_ids = set(sample_ids(freq, min(k, k_arima)))
    rows: dict[str, list[tuple[float, float, float]]] = {}  # method -> (engine sMAPE, official sMAPE, rel diff), ...
    mase: dict[str, list[tuple[float, float]]] = {}
    naive2_diff, n_seasonal, failures, cover = 0.0, 0, {}, {"ETS": [], "ARIMA": []}
    secs: dict[str, float] = {}

    def add(name, sid, f, x, y, m):
        o = official[name][sid]
        rows.setdefault(name, []).append((smape(y, f).mean(), smape(y, o).mean(),
                                          float(np.median(np.abs(f - o) / np.maximum(np.abs(o), 1e-9)))))
        s = mase_scale(x, m)
        mase.setdefault(name, []).append((np.mean(np.abs(y - f)) / s, np.mean(np.abs(y - o)) / s))

    def timed(name, alg, inputs):
        t0 = time.perf_counter()
        r = _call(eng, alg, inputs)
        secs[name] = secs.get(name, 0.0) + time.perf_counter() - t0
        if r.status.value != "succeeded":
            failures.setdefault(name, []).append(r.errors[:1])
            return None
        return r.outputs

    for sid in ids:
        m, h, x, y = meta[sid]["m"], meta[sid]["h"], train[sid], test[sid]
        des, si = deseasonalise(x, m, h)
        n_seasonal += bool(si.min() != 1 or si.max() != 1)
        base = timed("Naive2", "baselines", {"y": des.tolist(), "horizon": h, "season_length": 1})
        if base is not None:
            f = np.asarray(base["baselines"]["naive"]["mean"]) * si
            o = official["Naive2"][sid]
            naive2_diff = max(naive2_diff, float(np.max(np.abs(f - o) / np.maximum(np.abs(o), 1))))
            add("Naive2", sid, f, x, y, m)
        es = {}
        for name, spec in (("SES", {"trend": "none"}), ("Holt", {"trend": "add"}), ("Damped", {"trend": "add", "damped": True})):
            o = timed(name, "exponential_smoothing", {"y": des.tolist(), "horizon": h, "season_length": 1,
                                                       "seasonal": "none", **spec})
            if o is not None:
                es[name] = np.asarray(o["forecast"]) * si
                add(name, sid, es[name], x, y, m)
        if len(es) == 3:
            add("Com", sid, (es["SES"] + es["Holt"] + es["Damped"]) / 3, x, y, m)
        o = timed("ETS", "exponential_smoothing", {"y": x.tolist(), "horizon": h, "season_length": m,
                                                   "trend": "add", "damped": True, "seasonal": "add"})
        if o is not None:
            add("ETS", sid, np.asarray(o["forecast"]), x, y, m)
            cover["ETS"].append(float(np.mean((y >= np.asarray(o["lower"])) & (y <= np.asarray(o["upper"])))))
        if sid in arima_ids:
            o = timed("ARIMA", "arima", {"y": x.tolist(), "horizon": h, "season_length": m})
            if o is not None:
                add("ARIMA", sid, np.asarray(o["forecast"]), x, y, m)
                cover["ARIMA"].append(float(np.mean((y >= np.asarray(o["lower"])) & (y <= np.asarray(o["upper"])))))
    res = {"freq": freq, "n": len(ids), "n_arima": len(arima_ids), "seasonal_series": n_seasonal,
           "naive2_max_rel_diff": naive2_diff, "failures": {k: len(v) for k, v in failures.items()},
           "failure_examples": {k: v[:2] for k, v in failures.items()}, "seconds": secs, "methods": {}}
    for name, v in rows.items():
        a, b = np.array(v), np.array(mase[name])
        res["methods"][name] = {"n": len(v), "sMAPE_engine": float(a[:, 0].mean()), "sMAPE_official": float(a[:, 1].mean()),
                                "MASE_engine": float(b[:, 0].mean()), "MASE_official": float(b[:, 1].mean()),
                                "median_rel_diff": float(np.median(a[:, 2])),
                                "share_within_1pct": float(np.mean(a[:, 2] < 0.01))}
    res["coverage95"] = {k: float(np.mean(v)) if v else None for k, v in cover.items()}
    return res


def load_official(methods=("Naive2", "SES", "Holt", "Damped", "Com", "ETS", "ARIMA")) -> dict[str, dict[str, np.ndarray]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {k: official_forecasts(k) for k in methods}
