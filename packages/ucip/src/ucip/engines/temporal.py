"""Engine 15 — Temporal Analysis Engine: timestamp handling (time zones -> UTC, irregular sampling),
resampling, rolling windows, as-of joins, lag analysis, event-interval statistics, feature extraction,
change points, dynamic time warping, temporal graphs, motif discovery (matrix profile) and periodicity."""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np
from pydantic import Field
from scipy import signal, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus
from ucip.engines._shared import as_array, downsample

Timestamps = list[str] | list[float]


# an explicit UTC offset (or Z) after a clock time; a bare date such as 2026-01-01 has none
_HAS_OFFSET = re.compile(r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$")


def check_timezone(timezone: str | None) -> None:
    if timezone is None:
        return
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise InputValidationError(f"unknown IANA time zone {timezone!r} (e.g. 'Europe/Berlin', 'UTC')") from None


def to_utc_index(ts: Timestamps, name: str = "timestamps", timezone: str | None = None):
    """Parse ISO-8601 strings or epoch seconds into a UTC DatetimeIndex.

    Strings with an offset (or Z) keep it. Strings without one are wall-clock times in ``timezone`` (an IANA name,
    daylight-saving rules applied), or UTC when no zone is given. A wall-clock time that a DST change skips or
    repeats is refused rather than guessed. Epoch seconds are absolute and unaffected by ``timezone``."""
    import pandas as pd

    if len(ts) == 0:
        raise InputValidationError(f"{name}: empty")
    check_timezone(timezone)
    try:
        if isinstance(ts[0], str) and timezone is not None:
            s = pd.Series(ts)
            aware = s.str.strip().map(lambda x: bool(_HAS_OFFSET.search(x))).to_numpy(bool)
            out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
            if aware.any():
                out[aware] = pd.to_datetime(s[aware], utc=True, format="ISO8601")
            if (~aware).any():
                naive = pd.DatetimeIndex(pd.to_datetime(s[~aware], format="ISO8601"))
                try:
                    local = naive.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
                except (ValueError, TypeError) as exc:  # pandas' AmbiguousTimeError / NonExistentTimeError
                    kind = ("does not exist (skipped by a daylight-saving change)" if "nonexistent" in str(exc).lower()
                            else "is ambiguous (repeated by a daylight-saving change)")
                    when = re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?", str(exc))
                    raise InputValidationError(f"{name}: local time {when.group(0) if when else ''} {kind} in "
                                               f"{timezone}; give that time an explicit UTC offset") from None
                out[~aware] = local.tz_convert("UTC")
            idx = out
        elif isinstance(ts[0], str):
            idx = pd.to_datetime(pd.Series(ts), utc=True, format="ISO8601")
        else:
            idx = pd.to_datetime(pd.Series(np.asarray(ts, float)), unit="s", utc=True)
    except (ValueError, TypeError) as exc:
        raise InputValidationError(f"{name}: cannot parse timestamps ({exc})") from None
    return pd.DatetimeIndex(idx)


def seconds_between(idx) -> np.ndarray:
    """Successive differences of a DatetimeIndex in seconds, independent of its storage unit.

    ``asi8`` is in the index's own unit (nanoseconds in pandas 2, often microseconds in pandas 3), so dividing it
    by 1e9 is wrong whenever the unit is not ns."""
    return np.diff(np.asarray(idx.values)) / np.timedelta64(1, "s")


def _series(ts, values, name="values", timezone: str | None = None):
    import pandas as pd

    idx = to_utc_index(ts, timezone=timezone)
    v = np.asarray(values, dtype=float) if values is not None else np.ones(len(idx))
    if len(v) != len(idx):
        raise InputValidationError(f"{name} and timestamps must have equal length")
    if v.size > 5_000_000:
        raise InputValidationError("series too large")
    s = pd.Series(v, index=idx).sort_index()
    return s


# --------------------------------------------------------------------------- numerical kernels


def _dtw_py(a: np.ndarray, b: np.ndarray, w: int) -> tuple[float, np.ndarray]:
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - w), min(m, i + w)
        for j in range(lo, hi + 1):
            c = (a[i - 1] - b[j - 1]) ** 2
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m], D


_DTW_FAST = None


def _dtw_kernel():
    global _DTW_FAST
    if _DTW_FAST is None:
        try:
            import numba

            _DTW_FAST = numba.njit(cache=False)(_dtw_py)
        except Exception:  # noqa: BLE001 - numba optional
            _DTW_FAST = _dtw_py
    return _DTW_FAST


def dtw(a: np.ndarray, b: np.ndarray, window: int | None = None, path: bool = True):
    n, m = len(a), len(b)
    w = max(window if window is not None else max(n, m), abs(n - m))
    cost, D = _dtw_kernel()(np.ascontiguousarray(a, float), np.ascontiguousarray(b, float), int(w))
    p = []
    if path and np.isfinite(cost):
        i, j = n, m
        while i > 0 and j > 0:
            p.append((i - 1, j - 1))
            k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
            i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j) if k == 1 else (i, j - 1))
        p = p[::-1]
    return float(np.sqrt(cost)), p


def matrix_profile(T: np.ndarray, m: int, exclusion: int | None = None, ctx=None) -> tuple[np.ndarray, np.ndarray]:
    """Self-join matrix profile (z-normalized Euclidean) via the STOMP recurrence, O(n^2) time, O(n) memory."""
    n = len(T) - m + 1
    if n < 2:
        raise InputValidationError("series shorter than window")
    excl = exclusion if exclusion is not None else max(1, m // 4)
    cs, cs2 = np.concatenate([[0], np.cumsum(T)]), np.concatenate([[0], np.cumsum(T**2)])
    mu = (cs[m:] - cs[:-m]) / m
    sig = np.sqrt(np.maximum((cs2[m:] - cs2[:-m]) / m - mu**2, 0))
    flat = sig < 1e-12
    sig = np.where(flat, 1.0, sig)
    first = np.array([T[j: j + m] @ T[:m] for j in range(n)])  # QT for i = 0
    QT = first.copy()
    P = np.full(n, np.inf)
    I = np.zeros(n, dtype=int)  # noqa: E741
    for i in range(n):
        if i > 0:
            QT[1:] = QT[:-1] - T[: n - 1] * T[i - 1] + T[m: m + n - 1] * T[i + m - 1]
            QT[0] = first[i]
        d2 = 2 * m * (1 - (QT - m * mu * mu[i]) / (m * sig * sig[i]))
        d2 = np.maximum(d2, 0)
        if flat[i]:  # convention: constant subsequences are at distance 0 from each other, sqrt(m) from others
            d2 = np.where(flat, 0.0, float(m))
        else:
            d2 = np.where(flat, float(m), d2)
        d2[max(0, i - excl): min(n, i + excl + 1)] = np.inf
        j = int(np.argmin(d2))
        P[i], I[i] = d2[j], j
        if ctx is not None and i % 500 == 0:
            ctx.check_cancelled()
            ctx.progress(i / n, "matrix profile")
    return np.sqrt(P), I


def _sample_entropy(x: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float | None:
    """SampEn(m, r = r_factor * std) with Chebyshev distance, self-matches excluded (Richman & Moorman 2000)."""
    r = r_factor * x.std()
    if r <= 0:
        return None
    nt = len(x) - m

    def count(k):
        E = np.lib.stride_tricks.sliding_window_view(x, k)[:nt]
        c = 0
        for i in range(nt - 1):  # row-wise to keep memory O(n)
            c += int(np.sum(np.max(np.abs(E[i + 1:] - E[i]), axis=1) <= r))
        return c

    b, a = count(m), count(m + 1)
    return float(-np.log(a / b)) if a > 0 and b > 0 else None


# --------------------------------------------------------------------------- inputs


class RepInputs(Inputs):
    timezone: str | None = Field(None, description="IANA zone (e.g. 'Europe/Berlin') for timestamps without a UTC "
                                                 "offset; default UTC. DST-skipped or repeated times are refused")
    timestamps: Timestamps = Field(..., min_length=2, max_length=1_000_000,
                                   description="ISO-8601 strings with offsets (converted to UTC) or epoch seconds")
    values: list[float] | None = None
    gap_factor: float = Field(3.0, gt=1, description="gap = interval > gap_factor * median interval")


class ResampleInputs(Inputs):
    timezone: str | None = Field(None, description="IANA zone (e.g. 'Europe/Berlin') for timestamps without a UTC "
                                                 "offset; default UTC. DST-skipped or repeated times are refused")
    timestamps: Timestamps = Field(..., min_length=1, max_length=1_000_000)
    values: list[float]
    rule: str = Field(..., max_length=20, description="pandas offset alias, e.g. '1h', '15min', '1D'")
    aggregation: Literal["mean", "sum", "min", "max", "median", "count", "first", "last", "std"] = "mean"
    missing: Literal["keep_nan", "interpolate", "ffill", "zero"] = "keep_nan"


class RollingInputs(Inputs):
    timezone: str | None = Field(None, description="IANA zone (e.g. 'Europe/Berlin') for timestamps without a UTC "
                                                 "offset; default UTC. DST-skipped or repeated times are refused")
    timestamps: Timestamps | None = Field(None, description="required for time-based windows like '3h'")
    values: list[float] = Field(..., min_length=1, max_length=1_000_000)
    window: int | str = Field(..., description="number of observations or time span ('3h')")
    statistics: list[Literal["mean", "std", "min", "max", "sum", "median", "count"]] = ["mean", "std"]
    center: bool = False
    min_periods: int | None = Field(None, ge=1)


class JoinInputs(Inputs):
    timezone: str | None = Field(None, description="IANA zone (e.g. 'Europe/Berlin') for timestamps without a UTC "
                                                 "offset; default UTC. DST-skipped or repeated times are refused")
    left_timestamps: Timestamps = Field(..., min_length=1, max_length=1_000_000)
    left_values: dict[str, list[float]] = Field({}, description="left table columns")
    right_timestamps: Timestamps = Field(..., min_length=1, max_length=1_000_000)
    right_values: dict[str, list[float]] = Field(..., min_length=1)
    direction: Literal["backward", "forward", "nearest"] = "backward"
    tolerance: str | None = Field(None, max_length=20, description="max time distance, e.g. '5min'")


class LagInputs(Inputs):
    x: list[float] = Field(..., min_length=10, max_length=1_000_000, description="equally spaced driver series")
    y: list[float] = Field(..., min_length=10, max_length=1_000_000)
    max_lag: int = Field(20, ge=1, le=10_000)
    alpha: float = Field(0.05, gt=0, lt=1)
    prewhiten: bool = Field(False, description="fit AR(p) to x and filter both series (removes autocorrelation)")
    sample_interval: float = Field(1.0, gt=0)


class EventInputs(Inputs):
    timezone: str | None = Field(None, description="IANA zone (e.g. 'Europe/Berlin') for timestamps without a UTC "
                                                 "offset; default UTC. DST-skipped or repeated times are refused")
    timestamps: Timestamps = Field(..., min_length=3, max_length=1_000_000)


class FeatureInputs(Inputs):
    values: list[float] = Field(..., min_length=4, max_length=1_000_000)
    sample_interval: float = Field(1.0, gt=0)


class ChangePointInputs(Inputs):
    values: list[float] | list[list[float]] = Field(..., min_length=10, max_length=200_000)
    method: Literal["pelt", "binseg", "window", "dynp"] = "pelt"
    model: Literal["l2", "l1", "rbf", "normal"] = "l2"
    penalty: float | None = Field(None, gt=0, description="default: BIC-style 2 * sigma^2 * log(n) * d (l2)")
    n_breakpoints: int | None = Field(None, ge=1, le=1000)
    min_size: int = Field(5, ge=2)
    width: int = Field(50, ge=4, description="window method width")


class DTWInputs(Inputs):
    a: list[float] = Field(..., min_length=1, max_length=20_000)
    b: list[float] = Field(..., min_length=1, max_length=20_000)
    window: int | None = Field(None, ge=0, description="Sakoe-Chiba band half-width (samples)")
    znormalize: bool = False


class SimilarityInputs(Inputs):
    sequences: dict[str, list[float]] = Field(..., min_length=2, max_length=200)
    metric: Literal["dtw", "euclidean", "correlation"] = "dtw"
    window: int | None = Field(None, ge=0)
    znormalize: bool = True


class TemporalGraphInputs(Inputs):
    events: list[tuple[Any, Any, float]] = Field(..., min_length=1, max_length=1_000_000, description="[u, v, t]")
    window: float = Field(..., gt=0)
    directed: bool = False
    t0: float | None = None


class MotifInputs(Inputs):
    values: list[float] = Field(..., min_length=8, max_length=5000)
    window: int = Field(..., ge=3, le=1000)
    top_k: int = Field(3, ge=1, le=20)
    exclusion: int | None = Field(None, ge=1)


class PeriodicityInputs(Inputs):
    values: list[float] = Field(..., min_length=8, max_length=1_000_000)
    timestamps: list[float] | None = Field(None, description="irregular sample times -> Lomb-Scargle")
    sample_interval: float = Field(1.0, gt=0)
    max_period: float | None = Field(None, gt=0)


# --------------------------------------------------------------------------- engine


class TemporalEngine(Engine):
    id = "temporal"
    number = 15
    name = "Temporal Analysis Engine"
    description = ("Temporal data handling and pattern analysis: time-zone-aware timestamp parsing to UTC with "
                   "irregular-sampling diagnostics, resampling with explicit missing-value policy, rolling windows, "
                   "as-of temporal joins, lagged cross-correlation, event-interval statistics (burstiness, memory), "
                   "feature extraction, change-point detection, dynamic time warping and sequence similarity, "
                   "time-windowed graph statistics, matrix-profile motif discovery and periodicity detection.")
    subsystem = "data-and-signals"
    domains = ["sensors", "finance", "epidemiology", "operations", "neuroscience", "social-systems", "climate"]
    primary_packages = ["pandas", "numpy", "scipy", "ruptures", "networkx", "numba"]
    optional_packages = ["tsfresh", "stumpy", "sktime", "tslearn"]
    data_modalities = ["time-series", "event-streams", "temporal-networks"]
    assumptions = ["Naive ISO timestamps (no offset) are interpreted as UTC", "Numeric timestamps are epoch seconds"]
    limitations = ["Motif discovery is an exact O(n^2) matrix profile bounded to n <= 5000.",
                   "Feature extraction is a compact tsfresh-like subset (about 20 features), not the full tsfresh catalogue.",
                   "Lag analysis assumes equally spaced, aligned series; resample first."]
    planned = ["tsfresh full feature catalogue adapter", "stumpy-based scalable matrix profile", "multivariate DTW",
               "temporal motifs in networks", "Hawkes-process event models"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = "Known lag (y_t = x_{t-7} + noise) recovered by cross-correlation; injected mean shift detected by PELT."

    # ------------------------------------------------------------------ representation
    @algorithm("time_series_representation", inputs=RepInputs,
               capabilities=["timestamp_parsing", "timezone_normalization", "irregular_sampling_diagnostics"],
               backend="pandas (UTC DatetimeIndex)", complexity="O(n log n)")
    def time_series_representation(self, p: RepInputs, ctx) -> Out:
        """Parse timestamps to UTC, sort, detect duplicates, gaps and sampling irregularity."""
        s = _series(p.timestamps, p.values, timezone=p.timezone)
        raw = to_utc_index(p.timestamps, timezone=p.timezone)
        dt = seconds_between(s.index)
        med = float(np.median(dt)) if len(dt) else 0.0
        gaps = np.where(dt > p.gap_factor * med)[0] if med > 0 else np.array([], int)
        import pandas as pd

        freq = pd.infer_freq(s.index[~s.index.duplicated()]) if len(s) >= 3 else None
        cv = float(np.std(dt) / np.mean(dt)) if len(dt) and np.mean(dt) > 0 else 0.0
        out = Out({"timestamps_utc": [t.isoformat() for t in s.index[:100_000]], "values": s.to_numpy()[:100_000],
                   "n": len(s), "start_utc": s.index[0].isoformat(), "end_utc": s.index[-1].isoformat(),
                   "was_sorted": bool(raw.is_monotonic_increasing), "n_duplicates": int(s.index.duplicated().sum()),
                   "median_interval_s": med, "min_interval_s": float(dt.min()) if len(dt) else None,
                   "max_interval_s": float(dt.max()) if len(dt) else None, "interval_cv": cv,
                   "regular": bool(cv < 1e-9), "inferred_frequency": freq,
                   "gaps": [{"after": s.index[i].isoformat(), "before": s.index[i + 1].isoformat(), "seconds": float(dt[i])}
                            for i in gaps[:1000]]})
        if not out.outputs["regular"]:
            out.warnings.append("Irregular sampling: resample (with an explicit missing-value policy) before methods "
                                "that assume equal spacing.")
        return out

    # ------------------------------------------------------------------ resample
    @algorithm("resample", inputs=ResampleInputs, capabilities=["resampling", "aggregation", "missing_data_handling"],
               backend="pandas.Series.resample", complexity="O(n)",
               assumptions=["Bins are left-closed, left-labelled, in UTC"])
    def resample(self, p: ResampleInputs, ctx) -> Out:
        """Aggregate to a regular grid with an explicit missing-value policy."""
        s = _series(p.timestamps, p.values, timezone=p.timezone)
        try:
            r = s.resample(p.rule)
        except (ValueError, TypeError) as exc:
            raise InputValidationError(f"invalid rule '{p.rule}': {exc}") from None
        agg = getattr(r, p.aggregation)()
        counts = r.count()
        empty = counts == 0
        if p.aggregation in ("sum", "count"):
            agg = agg.where(~empty)  # make emptiness explicit rather than 0
        filled = agg.copy()
        if p.missing == "interpolate":
            filled = filled.interpolate(method="time", limit_area="inside")
        elif p.missing == "ffill":
            filled = filled.ffill()
        elif p.missing == "zero":
            filled = filled.fillna(0.0)
        out = Out({"timestamps_utc": [t.isoformat() for t in filled.index], "values": filled.to_numpy(),
                   # NaN marks a bin left empty by the missing-value policy (counted in n_missing_after_policy)
                   "observations_per_bin": counts.to_numpy(), "n_bins": len(filled), "n_empty_bins": int(empty.sum()),
                   "n_filled": int((agg.isna() & filled.notna()).sum()), "n_missing_after_policy": int(filled.isna().sum()),
                   "missing_policy": p.missing, "aggregation": p.aggregation, "rule": p.rule},
                  nan_means_missing={"values"})
        if empty.any() and p.missing != "keep_nan":
            out.warnings.append(f"{int(empty.sum())} empty bins filled by '{p.missing}': filled values are imputed, not observed.")
        x, yv = downsample(np.arange(len(filled)), filled.to_numpy())
        out.visualizations.append(viz.line(f"Resampled ({p.rule}, {p.aggregation})", x, {"value": yv}, "bin", "value"))
        return out

    # ------------------------------------------------------------------ rolling
    @algorithm("rolling_window", inputs=RollingInputs, capabilities=["rolling_statistics", "time_windows"],
               backend="pandas rolling (count or time-based windows)", complexity="O(n * window)")
    def rolling_window(self, p: RollingInputs, ctx) -> Out:
        """Rolling statistics over count-based or time-based windows."""
        import pandas as pd

        if isinstance(p.window, str):
            if p.timestamps is None:
                raise InputValidationError("time-based windows need timestamps")
            s = _series(p.timestamps, p.values, timezone=p.timezone)
            if p.center:
                raise InputValidationError("centered time-based windows are not supported")
        else:
            if p.window < 1:
                raise InputValidationError("window must be >= 1")
            s = _series(p.timestamps, p.values, timezone=p.timezone) if p.timestamps is not None else pd.Series(np.asarray(p.values, float))
        try:
            r = s.rolling(p.window, center=p.center, min_periods=p.min_periods)
            res = {st: getattr(r, st)().to_numpy() for st in p.statistics}
        except ValueError as exc:
            raise InputValidationError(f"invalid window: {exc}") from None
        out = Out({"statistics": res, "window": p.window, "n": len(s)}, nan_means_missing={"statistics"})
        if isinstance(s.index, pd.DatetimeIndex):
            out.outputs["timestamps_utc"] = [t.isoformat() for t in s.index]
        names = ["value", *res]
        arrs = downsample(np.arange(len(s)), s.to_numpy(), *res.values())
        out.visualizations.append(viz.line("Rolling statistics", arrs[0], dict(zip(names, arrs[1:], strict=True)),
                                           "index", "value"))
        return out

    # ------------------------------------------------------------------ temporal join
    @algorithm("temporal_join", inputs=JoinInputs, capabilities=["temporal_join", "as_of_join"],
               backend="pandas.merge_asof", complexity="O((n + m) log(n + m))",
               assumptions=["Both tables are aligned in UTC; the 'backward' direction never uses future right rows"])
    def temporal_join(self, p: JoinInputs, ctx) -> Out:
        """As-of join: attach to each left row the nearest right row in time within a tolerance."""
        import pandas as pd

        L = pd.DataFrame({"t": to_utc_index(p.left_timestamps, "left_timestamps", p.timezone)})
        for k, v in p.left_values.items():
            if len(v) != len(L):
                raise InputValidationError(f"left column {k} length mismatch")
            L[k] = v
        R = pd.DataFrame({"t": to_utc_index(p.right_timestamps, "right_timestamps", p.timezone)})
        for k, v in p.right_values.items():
            if len(v) != len(R):
                raise InputValidationError(f"right column {k} length mismatch")
            R[f"right_{k}" if k in L.columns else k] = v
        R["_right_time"] = R["t"]
        # stable sorts: among right rows with the same timestamp the last one supplied is the one matched, whatever
        # the platform's sort; an unstable sort made the choice arbitrary
        L, R = L.sort_values("t", kind="stable"), R.sort_values("t", kind="stable")
        n_dup_right = int(R["t"].duplicated().sum())
        tol = pd.Timedelta(p.tolerance) if p.tolerance else None
        M = pd.merge_asof(L, R, on="t", direction=p.direction, tolerance=tol)
        matched = M["_right_time"].notna()
        lag = (M["t"] - M["_right_time"]).dt.total_seconds()
        cols = {c: M[c].to_numpy() for c in M.columns if c not in ("t", "_right_time")}
        out = Out({"timestamps_utc": [t.isoformat() for t in M["t"]], "columns": cols,
                   "matched_right_time_utc": [t.isoformat() if pd.notna(t) else None for t in M["_right_time"]],
                   "time_offset_s": lag.to_numpy(), "n_matched": int(matched.sum()), "n_unmatched": int((~matched).sum()),
                   "direction": p.direction, "tolerance": p.tolerance},
                  nan_means_missing={"columns", "time_offset_s"})  # NaN marks an unmatched left row
        out.outputs["n_duplicate_right_timestamps"] = n_dup_right
        if n_dup_right:
            out.warnings.append(f"{n_dup_right} duplicate right timestamps: for equal timestamps the "
                                "last row supplied is matched, so the result depends on the order of those rows")
        if p.direction == "backward":
            out.check("no_future_leakage", bool((lag[matched] >= 0).all()), None)
        return out

    # ------------------------------------------------------------------ lag analysis
    @algorithm("lag_analysis", inputs=LagInputs, capabilities=["lagged_cross_correlation", "lead_lag_analysis"],
               backend="numpy normalized cross-correlation (optional AR prewhitening via statsmodels)",
               complexity="O(n * max_lag)",
               assumptions=["Equally spaced, aligned, (approximately) stationary series",
                            "Significance band +-z/sqrt(n) assumes white noise (prewhiten otherwise)"])
    def lag_analysis(self, p: LagInputs, ctx) -> Out:
        """Cross-correlation over lags; positive best lag means x leads y."""
        x, y = as_array(p.x, "x", 1), as_array(p.y, "y", 1)
        if len(x) != len(y):
            raise InputValidationError("x and y must have equal length")
        if p.max_lag >= len(x) - 2:
            raise InputValidationError("max_lag too large for series length")
        if p.prewhiten:
            from statsmodels.tsa.ar_model import AutoReg, ar_select_order

            sel = ar_select_order(x, maxlag=min(20, len(x) // 5))
            lags = sel.ar_lags or [1]
            res = AutoReg(x, lags=lags).fit()
            phi = np.zeros(max(lags) + 1)
            phi[0] = 1
            for lag_, c in zip(lags, res.params[1:], strict=True):
                phi[lag_] = -c
            x = signal.lfilter(phi, [1.0], x)[max(lags):]
            y = signal.lfilter(phi, [1.0], y)[max(lags):]
        xz = (x - x.mean()) / (x.std() or 1)
        yz = (y - y.mean()) / (y.std() or 1)
        n = len(xz)
        lags = np.arange(-p.max_lag, p.max_lag + 1)
        cc = np.array([np.sum(xz[: n - k] * yz[k:]) / n if k >= 0 else np.sum(xz[-k:] * yz[: n + k]) / n for k in lags])
        band = stats.norm.ppf(1 - p.alpha / 2) / np.sqrt(n)
        i = int(np.argmax(np.abs(cc)))
        out = Out({"lags": lags, "lag_times": lags * p.sample_interval, "cross_correlation": cc,
                   "significance_band": float(band), "best_lag": int(lags[i]), "best_lag_time": float(lags[i] * p.sample_interval),
                   "best_correlation": float(cc[i]), "significant": bool(abs(cc[i]) > band),
                   "significant_lags": lags[np.abs(cc) > band].tolist(), "prewhitened": p.prewhiten,
                   "convention": "positive lag k: y(t) correlates with x(t - k), i.e. x leads y by k samples"})
        out.check("best_lag_significant", abs(cc[i]) > band, float(cc[i]), severity="warning")
        out.warnings.append("A lagged correlation is not evidence of causation; common drivers or autocorrelation can "
                            "produce it.")
        out.visualizations.append(viz.bar("Cross-correlation by lag", lags.tolist(), cc.tolist(), "correlation"))
        return out

    # ------------------------------------------------------------------ event intervals
    @algorithm("event_intervals", inputs=EventInputs, capabilities=["inter_event_times", "burstiness", "memory_coefficient"],
               backend="numpy/scipy", complexity="O(n log n)",
               assumptions=["Events are point events; simultaneous events produce zero intervals"])
    def event_intervals(self, p: EventInputs, ctx) -> Out:
        """Inter-event times, burstiness B = (s - m)/(s + m), memory coefficient, Poisson (exponential) comparison."""
        idx = to_utc_index(p.timestamps, timezone=p.timezone).sort_values()
        tau = seconds_between(idx)
        mu, sd = float(tau.mean()), float(tau.std())
        B = (sd - mu) / (sd + mu) if sd + mu > 0 else 0.0
        M = float(np.corrcoef(tau[:-1], tau[1:])[0, 1]) if len(tau) > 3 and np.std(tau[:-1]) > 0 and np.std(tau[1:]) > 0 else None
        ks = stats.kstest(tau, "expon", args=(0, mu)) if mu > 0 else None
        out = Out({"n_events": len(idx), "inter_event_times_s": tau[:100_000], "mean_interval_s": mu, "std_interval_s": sd,
                   "coefficient_of_variation": sd / mu if mu > 0 else None, "burstiness": float(B),
                   "memory_coefficient": M, "event_rate_per_s": 1 / mu if mu > 0 else None,
                   "poisson_ks_statistic": float(ks.statistic) if ks else None,
                   "poisson_ks_p_value": float(ks.pvalue) if ks else None,
                   "interpretation": "B ~ -1 periodic, ~0 Poisson, -> 1 bursty; M > 0: long intervals follow long intervals. "
                                     "KS p-value is approximate because the rate is estimated from the data."})
        out.visualizations.append(viz.histogram("Inter-event times (s)", tau[:100_000].tolist()))
        return out

    # ------------------------------------------------------------------ features
    @algorithm("feature_extraction", inputs=FeatureInputs, capabilities=["temporal_feature_extraction"],
               backend="numpy/scipy (tsfresh-like subset)", complexity="O(n log n)")
    def feature_extraction(self, p: FeatureInputs, ctx) -> Out:
        """Compact catalogue of time-series features (statistics, autocorrelation, trend, complexity, spectrum)."""
        x = as_array(p.values, "values", 1)
        n = len(x)
        xc = x - x.mean()
        var = float(np.var(x))
        ac1 = float(np.sum(xc[:-1] * xc[1:]) / (n * var)) if var > 0 else 0.0
        slope, intercept, r, pv, _ = stats.linregress(np.arange(n) * p.sample_interval, x)
        above = x > x.mean()
        runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], above.astype(int), [0]]))))[::2]
        f, P = signal.periodogram(x, fs=1 / p.sample_interval, detrend="constant")
        centroid = float((f * P).sum() / P.sum()) if P.sum() > 0 else 0.0
        peaks, _ = signal.find_peaks(x)
        feats = {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max()),
                 "median": float(np.median(x)), "skewness": float(stats.skew(x)) if var > 0 else 0.0,
                 "kurtosis": float(stats.kurtosis(x)) if var > 0 else 0.0, "autocorrelation_lag1": ac1,
                 "abs_energy": float(np.sum(x**2)), "mean_abs_change": float(np.mean(np.abs(np.diff(x)))),
                 "cid_ce": float(np.sqrt(np.sum(np.diff((x - x.mean()) / (x.std() or 1)) ** 2))),
                 "linear_trend_slope": float(slope), "linear_trend_r2": float(r**2), "linear_trend_p": float(pv),
                 "number_of_peaks": int(len(peaks)), "count_above_mean": int(above.sum()),
                 "longest_strike_above_mean": int(runs.max()) if len(runs) else 0,
                 "mean_crossings": int(np.sum(np.diff(above.astype(int)) != 0)),
                 "spectral_centroid": centroid, "dominant_frequency": float(f[1:][np.argmax(P[1:])]) if len(f) > 1 else 0.0,
                 "spectral_entropy": float(stats.entropy(P[1:] / P[1:].sum())) if P[1:].sum() > 0 else 0.0}
        feats["sample_entropy"] = _sample_entropy(x) if 10 <= n <= 3000 else None
        out = Out({"features": feats, "n": n})
        out.visualizations.append(viz.table("Features", ["feature", "value"], [[k, v] for k, v in feats.items()]))
        return out

    # ------------------------------------------------------------------ change points
    @algorithm("change_point_detection", inputs=ChangePointInputs, capabilities=["change_point_detection", "segmentation"],
               backend="ruptures (PELT / binary segmentation / window / dynamic programming)", requires=["ruptures"],
               complexity="O(n) to O(n^2) (PELT); O(K n^2) dynp",
               assumptions=["Piecewise-stationary signal in the chosen cost model (l2 = mean shifts)"])
    def change_point_detection(self, p: ChangePointInputs, ctx) -> Out:
        """Detect change points; returns segment boundaries and per-segment means."""
        import ruptures as rpt

        X = as_array(p.values, "values")
        if X.ndim == 1:
            X = X[:, None]
        n, d = X.shape
        if p.method == "pelt":
            algo = rpt.Pelt(model=p.model, min_size=p.min_size, jump=1)
        elif p.method == "binseg":
            algo = rpt.Binseg(model=p.model, min_size=p.min_size, jump=1)
        elif p.method == "window":
            algo = rpt.Window(width=min(p.width, n // 2), model=p.model, min_size=p.min_size, jump=1)
        else:
            algo = rpt.Dynp(model=p.model, min_size=p.min_size, jump=1)
        algo.fit(X)
        if p.method == "dynp" and p.n_breakpoints is None:
            raise InputValidationError("dynp needs n_breakpoints")
        if p.n_breakpoints is not None and p.method != "pelt":
            bk = algo.predict(n_bkps=p.n_breakpoints)
            pen = None
        else:
            sigma2 = float(np.median(np.var(np.diff(X, axis=0), axis=0) / 2)) or 1.0
            pen = p.penalty if p.penalty is not None else (2 * sigma2 * np.log(n) * d if p.model == "l2" else 2 * np.log(n) * d)
            bk = algo.predict(pen=pen)
        cps = [int(b) for b in bk[:-1]]
        bounds = [0, *cps, n]
        segs = [{"start": bounds[i], "end": bounds[i + 1], "mean": X[bounds[i]: bounds[i + 1]].mean(0).tolist(),
                 "std": X[bounds[i]: bounds[i + 1]].std(0).tolist()} for i in range(len(bounds) - 1)]
        out = Out({"change_points": cps, "n_change_points": len(cps), "segments": segs, "method": p.method,
                   "model": p.model, "penalty": pen,
                   "note": "change point index = first sample of the new segment"})
        xs, ys = downsample(np.arange(n), X[:, 0])
        out.visualizations.append(viz.line("Signal with change points", xs, {"signal": ys}, "index", "value"))
        return out

    # ------------------------------------------------------------------ DTW
    @algorithm("dynamic_time_warping", inputs=DTWInputs, capabilities=["temporal_alignment", "dynamic_time_warping"],
               backend="numpy/numba DTW with Sakoe-Chiba band", complexity="O(n * window)",
               assumptions=["Squared-difference local cost; distance = sqrt(accumulated cost)"])
    def dynamic_time_warping(self, p: DTWInputs, ctx) -> Out:
        """DTW distance and optimal warping path between two sequences."""
        a, b = as_array(p.a, "a", 1), as_array(p.b, "b", 1)
        if len(a) * min(len(b), 2 * (p.window or len(b)) + 1) > 2e8:
            raise InputValidationError("problem too large; use a Sakoe-Chiba window")
        if p.znormalize:
            a = (a - a.mean()) / (a.std() or 1)
            b = (b - b.mean()) / (b.std() or 1)
        d, path = dtw(a, b, p.window)
        eu = float(np.linalg.norm(a - b)) if len(a) == len(b) else None
        out = Out({"distance": d, "normalized_distance": d / (len(a) + len(b)), "path": path, "path_length": len(path),
                   "euclidean_distance": eu, "window": p.window})
        if eu is not None:
            out.check("dtw_not_above_euclidean", d <= eu + 1e-9, [d, eu])
        return out

    @algorithm("sequence_similarity", inputs=SimilarityInputs, capabilities=["sequence_similarity", "nearest_neighbours"],
               backend="DTW (numba) / Euclidean / correlation distance", complexity="O(k^2 * n * window)")
    def sequence_similarity(self, p: SimilarityInputs, ctx) -> Out:
        """Pairwise distance matrix and nearest neighbour for a set of sequences."""
        names = list(p.sequences)
        seqs = []
        for k in names:
            s = as_array(p.sequences[k], k, 1)
            if p.znormalize:
                s = (s - s.mean()) / (s.std() or 1)
            seqs.append(s)
        k = len(seqs)
        D = np.zeros((k, k))
        for i in range(k):
            ctx.check_cancelled()
            for j in range(i + 1, k):
                if p.metric == "dtw":
                    d = dtw(seqs[i], seqs[j], p.window, path=False)[0]
                elif len(seqs[i]) != len(seqs[j]):
                    raise InputValidationError("euclidean/correlation need equal-length sequences")
                elif p.metric == "euclidean":
                    d = float(np.linalg.norm(seqs[i] - seqs[j]))
                else:
                    d = float(1 - np.corrcoef(seqs[i], seqs[j])[0, 1])
                D[i, j] = D[j, i] = d
        nn = {names[i]: names[int(np.argmin(np.where(np.arange(k) == i, np.inf, D[i])))] for i in range(k)}
        out = Out({"names": names, "distance_matrix": D, "nearest_neighbour": nn, "metric": p.metric})
        out.visualizations.append(viz.heatmap("Sequence distances", D.tolist(), x=names, y=names, colorscale="Viridis"))
        return out

    # ------------------------------------------------------------------ temporal graph
    @algorithm("temporal_graph", inputs=TemporalGraphInputs, capabilities=["temporal_networks", "time_windowed_graph_metrics"],
               backend="networkx snapshots (ucip.core.systems.TemporalNetwork)", requires=["networkx"],
               complexity="O(windows * (V + E))")
    def temporal_graph(self, p: TemporalGraphInputs, ctx) -> Out:
        """Per-window edge counts, active nodes, density, components, plus node persistence."""
        import networkx as nx

        from ucip.core.systems import TemporalNetwork

        tn = TemporalNetwork(events=[(u, v, float(t)) for u, v, t in p.events], directed=p.directed)
        snaps = tn.snapshots(p.window, p.t0)
        if len(snaps) > 100_000:
            raise InputValidationError("too many windows")
        rows = []
        seen: dict[Any, int] = {}
        for t0, g in snaps:
            g.remove_nodes_from([n for n in list(g) if g.degree(n) == 0])
            nn = g.number_of_nodes()
            comps = (nx.number_weakly_connected_components(g) if p.directed else nx.number_connected_components(g)) if nn else 0
            rows.append({"window_start": t0, "n_events": sum(1 for _, _, t in p.events if t0 <= t < t0 + p.window),
                         "n_edges": g.number_of_edges(), "n_active_nodes": nn,
                         "density": nx.density(g) if nn > 1 else 0.0, "n_components": comps})
            for n in g:
                seen[n] = seen.get(n, 0) + 1
        out = Out({"windows": rows, "n_windows": len(rows), "window": p.window,
                   "node_activity_windows": {str(k): v for k, v in sorted(seen.items(), key=lambda kv: -kv[1])[:1000]}})
        out.visualizations.append(viz.line("Temporal graph activity", [r["window_start"] for r in rows],
                                           {"edges": [r["n_edges"] for r in rows], "active nodes": [r["n_active_nodes"] for r in rows]},
                                           "window start", "count"))
        return out

    # ------------------------------------------------------------------ motifs
    @algorithm("motif_discovery", inputs=MotifInputs, capabilities=["motif_discovery", "discord_detection", "matrix_profile"],
               backend="exact self-join matrix profile (STOMP recurrence, numpy)", complexity="O(n^2)",
               assumptions=["z-normalized Euclidean subsequence distance", "Trivial matches excluded within the exclusion zone"])
    def motif_discovery(self, p: MotifInputs, ctx) -> Out:
        """Top-k motifs (closest subsequence pairs) and the top discord via the matrix profile."""
        T = as_array(p.values, "values", 1)
        if p.window >= len(T) // 2:
            raise InputValidationError("window must be < n/2")
        P, I = matrix_profile(T, p.window, p.exclusion, ctx)  # noqa: E741
        excl = p.exclusion or max(1, p.window // 4)
        motifs, used = [], np.zeros(len(P), bool)
        for i in np.argsort(P):
            if len(motifs) >= p.top_k:
                break
            j = int(I[i])
            if used[i] or used[j] or not np.isfinite(P[i]):
                continue
            motifs.append({"index_a": int(min(i, j)), "index_b": int(max(i, j)), "distance": float(P[i])})
            for k in (i, j):
                used[max(0, k - excl): k + excl + 1] = True
        d = int(np.argmax(np.where(np.isfinite(P), P, -np.inf)))
        out = Out({"matrix_profile": P, "profile_index": I, "motifs": motifs, "window": p.window,
                   "discord": {"index": d, "distance": float(P[d])}})
        out.visualizations.append(viz.line("Matrix profile", list(range(len(P))), {"MP": P}, "index", "distance"))
        return out

    # ------------------------------------------------------------------ periodicity
    @algorithm("periodicity_detection", inputs=PeriodicityInputs, capabilities=["periodicity_detection", "spectral_analysis"],
               backend="scipy periodogram + Fisher's g test / Lomb-Scargle (irregular) + ACF", complexity="O(n log n)",
               assumptions=["Fisher's g test assumes Gaussian white noise under the null"])
    def periodicity_detection(self, p: PeriodicityInputs, ctx) -> Out:
        """Dominant period via periodogram (or Lomb-Scargle) with significance, cross-checked by the ACF."""
        x = as_array(p.values, "values", 1)
        x = x - x.mean()
        n = len(x)
        if p.timestamps is not None:
            t = as_array(p.timestamps, "timestamps", 1)
            if len(t) != n:
                raise InputValidationError("timestamps length mismatch")
            span = t.max() - t.min()
            fmin, fmax = 1 / span, 0.5 / np.median(np.diff(np.sort(t)))
            freqs = np.linspace(fmin, fmax, min(20 * n, 20000))
            P = signal.lombscargle(t, x, 2 * np.pi * freqs, normalize=True)
            method = "Lomb-Scargle"
            k = int(np.argmax(P))
            fap = float(min(1.0, len(freqs) / 10 * (1 - P[k]) ** ((n - 3) / 2)))
            sig = {"false_alarm_probability_approx": fap}
        else:
            freqs, P = signal.periodogram(x, fs=1 / p.sample_interval, detrend=False)
            freqs, P = freqs[1:], P[1:]
            method = "periodogram"
            k = int(np.argmax(P))
            g = P[k] / P.sum()
            m = len(P)
            # Fisher's g test p-value (first term approximation; exact for small p)
            pv = float(min(1.0, m * (1 - g) ** (m - 1)))
            sig = {"fisher_g": float(g), "fisher_p_value": pv}
        if p.max_period:
            mask = 1 / freqs <= p.max_period
            if mask.any():
                k = int(np.flatnonzero(mask)[np.argmax(P[mask])])
        period = float(1 / freqs[k])
        acf = None
        acf_period = None
        if p.timestamps is None:
            ac = np.correlate(x, x, "full")[n - 1:] / (np.sum(x**2) or 1)
            acf = ac[: min(n // 2, 2000)]
            pk, _ = signal.find_peaks(acf, height=0.1)
            acf_period = float(pk[0] * p.sample_interval) if len(pk) else None
        top = np.argsort(P)[::-1][:5]
        out = Out({"method": method, "dominant_period": period, "dominant_frequency": float(freqs[k]),
                   "power": float(P[k]), "significance": sig, "acf_first_peak_period": acf_period,
                   "top_periods": [float(1 / freqs[i]) for i in top], "acf": acf})
        fx, px = downsample(freqs, P)
        out.visualizations.append(viz.line(method, fx, {"power": px}, "frequency", "power"))
        return out
