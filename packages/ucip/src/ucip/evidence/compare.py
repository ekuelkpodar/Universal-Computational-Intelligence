"""One comparator for job, research and workflow replay (roadmap M3).

``compare_runs(a, b)`` compares two finished executions. It reports five separate facts and never folds
them into one "reproduced" flag:

* ``environment_match``: same engine version, implementation fingerprint, Python and package versions;
* ``exact_content_match``: canonical output content identical (artifact references resolved by digest,
  so moving an unchanged array to another storage URI changes nothing);
* ``numerical_agreement``: structure (keys and their order, shapes, dtype kind, units, finite masks) is
  identical first, then every numeric leaf agrees within the policy tolerance. Declared eigenpairs are
  compared through eigenspace projectors, so a rotated basis of a repeated eigenvalue agrees;
* ``statistical_agreement``: for outputs declared stochastic, prespecified distribution checks
  (two-sample Kolmogorov-Smirnov and a standardized mean difference); ``not_applicable`` otherwise;
* ``independent_replication``: both executions ran (no cache hit), are distinct, and neither was served
  from the other's result. Cached evidence can never count as an independent rerun.

Preconditions: both executions succeeded and carry outputs. A failed or incomplete execution returns
``comparable: false`` with the reason. Nothing is a pass by default.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

COMPARE_POLICY = "ucip.compare/1"

@dataclass(frozen=True)
class ComparePolicy:
    id: str = COMPARE_POLICY
    rtol: float = 1e-9
    atol: float = 1e-12
    eigen: tuple[tuple[str, str], ...] = ()  # (values path, vectors path) pairs, vectors as columns
    eigen_cluster_tol: float = 1e-8
    stochastic: tuple[str, ...] = ()  # leaf paths compared by distribution, not value
    ks_alpha: float = 0.01
    max_std_mean_diff: float = 0.2
    ignore: tuple[str, ...] = field(default=("cached", "elapsed_s", "timing", "execution_id", "started_at", "ended_at"))

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "rtol": self.rtol, "atol": self.atol, "eigen": [list(e) for e in self.eigen],
                "eigen_cluster_tol": self.eigen_cluster_tol, "stochastic": list(self.stochastic),
                "ks_alpha": self.ks_alpha, "max_std_mean_diff": self.max_std_mean_diff, "ignore": list(self.ignore)}

DEFAULT = ComparePolicy()

# ------------------------------------------------------------------ canonical content
def resolve_artifacts(obj: Any, digest_of=None) -> Any:
    """Replace artifact references by their content digest, independent of id or storage URI."""
    if isinstance(obj, dict):
        if "artifact_id" in obj or "uri" in obj and str(obj.get("uri", "")).startswith(("ucip-artifact://", "s3://", "file://")):
            sha = obj.get("sha256")
            if sha is None and digest_of is not None and obj.get("artifact_id"):
                sha = digest_of(obj["artifact_id"])
            if sha is None and str(obj.get("uri", "")).startswith("ucip-artifact://"):
                sha = str(obj["uri"]).split("://", 1)[1]
            rest = {k: resolve_artifacts(v, digest_of) for k, v in obj.items()
                    if k not in ("artifact_id", "uri", "id", "path", "created_at", "storage")}
            if sha is None:  # never let two unknown digests compare equal
                return {"$artifact_unresolved": str(obj.get("artifact_id") or obj.get("uri")), **rest}
            return {"$artifact_sha256": sha, **rest}
        return {k: resolve_artifacts(v, digest_of) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_artifacts(v, digest_of) for v in obj]
    return obj

def content_digest(obj: Any, digest_of=None, ignore: tuple[str, ...] = DEFAULT.ignore) -> str:
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ignore}
        if isinstance(o, list):
            return [strip(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return {"$nonfinite": repr(o)}
        return o

    data = json.dumps(strip(resolve_artifacts(obj, digest_of)), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode()).hexdigest()

# ------------------------------------------------------------------ structure + numbers
def _is_numeric_array(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float)) or x is None:
        return True
    if isinstance(x, list) and x:
        return all(_is_numeric_array(v) for v in x)
    return False

def _walk(a: Any, b: Any, path: str, pol: ComparePolicy, out: dict[str, Any]) -> None:
    if path in pol.stochastic:
        out["stochastic"].append(path)
        return
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = [k for k in a if k not in pol.ignore], [k for k in b if k not in pol.ignore]
        if set(ka) != set(kb):
            out["structure"].append({"path": path, "issue": "keys differ", "only_a": sorted(set(ka) - set(kb)),
                                     "only_b": sorted(set(kb) - set(ka))})
            return
        # mapping key order carries no meaning (PostgreSQL JSONB reorders keys); coordinate order is checked on lists
        if "units" in a and a.get("units") != b.get("units"):
            out["structure"].append({"path": f"{path}.units", "issue": "units differ", "a": a["units"], "b": b["units"]})
        for k in ka:
            _walk(a[k], b[k], f"{path}.{k}" if path else k, pol, out)
        return
    if _is_numeric_array(a) and _is_numeric_array(b) and (isinstance(a, list) or isinstance(b, list)
                                                         or isinstance(a, float) or isinstance(b, float)):
        try:
            xa, xb = np.asarray(a, dtype=float) if a is not None else np.asarray(np.nan), \
                np.asarray(b, dtype=float) if b is not None else np.asarray(np.nan)
        except (TypeError, ValueError):
            xa = xb = None
        if xa is None:
            if a != b:
                out["structure"].append({"path": path, "issue": "ragged numeric content differs"})
            return
        if xa.shape != xb.shape:
            out["structure"].append({"path": path, "issue": "shape differs", "a": list(xa.shape), "b": list(xb.shape)})
            return
        fa, fb = np.isfinite(xa), np.isfinite(xb)
        if not np.array_equal(fa, fb) or not np.array_equal(np.isnan(xa), np.isnan(xb)):
            out["structure"].append({"path": path, "issue": "finite masks differ",
                                     "n_mismatch": int(np.sum(fa != fb) + np.sum(np.isnan(xa) != np.isnan(xb)))})
            return
        if not np.array_equal(xa[~fa], xb[~fb]):  # +inf vs -inf
            out["structure"].append({"path": path, "issue": "non-finite values differ"})
            return
        out["n_leaves"] += 1
        out["n_values"] += int(xa.size)
        if fa.any():
            d = np.abs(xa[fa] - xb[fb])
            lim = pol.atol + pol.rtol * np.abs(xa[fa])
            worst = float(np.max(d / np.maximum(lim, 1e-300)))
            if worst > out["worst_ratio"]:
                out["worst_ratio"], out["worst_path"] = worst, path
            if np.any(d > lim):
                out["numeric"].append({"path": path, "max_abs_diff": float(d.max()), "n_outside": int(np.sum(d > lim))})
        return
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        out["structure"].append({"path": path, "issue": "type differs", "a": type(a).__name__, "b": type(b).__name__})
        return
    if isinstance(a, list):
        if a != b and len(a) == len(b) and all(isinstance(x, str) for x in a + b) and sorted(a) == sorted(b):
            out["structure"].append({"path": path, "issue": "coordinate order differs", "a": a[:20], "b": b[:20]})
            return
        if len(a) != len(b):
            out["structure"].append({"path": path, "issue": "length differs", "a": len(a), "b": len(b)})
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _walk(x, y, f"{path}[{i}]", pol, out)
        return
    if a != b:
        out["structure"].append({"path": path, "issue": "value differs", "a": str(a)[:80], "b": str(b)[:80]})

def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = obj[part]
    return obj

def eigenspace_agreement(vals_a, vecs_a, vals_b, vecs_b, *, cluster_tol: float = 1e-8, tol: float = 1e-6) -> dict[str, Any]:
    """Compare eigenpairs through projectors onto (clusters of) repeated eigenvalues; basis-independent."""
    la, lb = np.asarray(vals_a, complex), np.asarray(vals_b, complex)
    Va, Vb = np.asarray(vecs_a, complex), np.asarray(vecs_b, complex)
    if la.shape != lb.shape or Va.shape != Vb.shape:
        return {"agree": False, "reason": "shape differs"}
    oa, ob = np.lexsort((la.imag, la.real)), np.lexsort((lb.imag, lb.real))
    la, lb, Va, Vb = la[oa], lb[ob], Va[:, oa], Vb[:, ob]
    if np.max(np.abs(la - lb), initial=0.0) > tol * max(1.0, float(np.max(np.abs(la), initial=0.0))):
        return {"agree": False, "reason": "eigenvalues differ", "max_diff": float(np.max(np.abs(la - lb)))}
    clusters, start = [], 0
    for i in range(1, la.size + 1):
        if i == la.size or abs(la[i] - la[i - 1]) > cluster_tol * max(1.0, abs(la[i - 1])):
            clusters.append((start, i))
            start = i
    worst = 0.0
    for s, e in clusters:
        Qa, _ = np.linalg.qr(Va[:, s:e])
        Qb, _ = np.linalg.qr(Vb[:, s:e])
        worst = max(worst, float(np.linalg.norm(Qa @ Qa.conj().T - Qb @ Qb.conj().T, 2)))
    return {"agree": worst <= tol, "max_projector_distance": worst, "clusters": [e - s for s, e in clusters]}

def _stochastic(a: Any, b: Any, pol: ComparePolicy) -> dict[str, Any]:
    from scipy import stats

    xa, xb = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))
    xa, xb = xa[np.isfinite(xa)], xb[np.isfinite(xb)]
    if xa.size < 10 or xb.size < 10:
        return {"status": "unavailable", "reason": "fewer than 10 finite samples"}
    ks = stats.ks_2samp(xa, xb)
    sd = float(np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)) or 1e-300
    smd = abs(float(xa.mean() - xb.mean())) / sd
    ok = ks.pvalue > pol.ks_alpha and smd < pol.max_std_mean_diff
    return {"status": "passed" if ok else "failed", "ks_pvalue": float(ks.pvalue), "std_mean_diff": smd,
            "rule": f"KS p > {pol.ks_alpha} and |mean diff| / pooled sd < {pol.max_std_mean_diff}"}

# ------------------------------------------------------------------ executions
def _env(job: dict[str, Any]) -> dict[str, Any]:
    prov = ((job.get("result") or {}).get("provenance") or {})
    return {"engine_version": prov.get("engine_version"), "python": prov.get("python_version"),
            "packages": prov.get("package_versions"), "platform": prov.get("platform"),
            "implementation": (job.get("identity") or {}).get("implementation")}

def compare_outputs(a: Any, b: Any, pol: ComparePolicy = DEFAULT, digest_of=None) -> dict[str, Any]:
    ra, rb = resolve_artifacts(a, digest_of), resolve_artifacts(b, digest_of)
    unresolved = "$artifact_unresolved" in json.dumps(ra, default=str) + json.dumps(rb, default=str)
    exact = not unresolved and content_digest(ra, ignore=pol.ignore) == content_digest(rb, ignore=pol.ignore)
    acc: dict[str, Any] = {"structure": [], "numeric": [], "stochastic": [], "n_leaves": 0, "n_values": 0,
                           "worst_ratio": 0.0, "worst_path": None}
    eig_paths = {p for pair in pol.eigen for p in pair}
    pol_walk = ComparePolicy(**{**pol.__dict__, "stochastic": tuple(pol.stochastic) + tuple(eig_paths)})
    _walk(ra, rb, "", pol_walk, acc)
    eig = []
    for vp, vecp in pol.eigen:
        try:
            eig.append({"values": vp, "vectors": vecp, **eigenspace_agreement(_get(ra, vp), _get(ra, vecp), _get(rb, vp),
                                                                             _get(rb, vecp),
                                                                             cluster_tol=pol.eigen_cluster_tol)})
        except (KeyError, TypeError, ValueError) as exc:
            eig.append({"values": vp, "vectors": vecp, "agree": False, "reason": f"missing or malformed: {exc}"})
    stoch = []
    for p in pol.stochastic:
        try:
            stoch.append({"path": p, **_stochastic(_get(ra, p), _get(rb, p), pol)})
        except (KeyError, TypeError, ValueError) as exc:
            stoch.append({"path": p, "status": "unavailable", "reason": f"missing or malformed: {exc}"})
    if unresolved:
        acc["structure"].insert(0, {"path": "", "issue": "artifact digest unresolved: content cannot be compared"})
    structure_ok = not acc["structure"]
    numeric_ok = structure_ok and not acc["numeric"] and all(e["agree"] for e in eig)
    return {"policy": pol.id, "exact_content_match": exact, "structure_match": structure_ok,
            "numerical_agreement": bool(exact or numeric_ok),
            "statistical_agreement": ("not_applicable" if not stoch else
                                      "passed" if all(s["status"] == "passed" for s in stoch) else
                                      "unavailable" if any(s["status"] == "unavailable" for s in stoch) else "failed"),
            "structure_issues": acc["structure"][:20], "numeric_issues": acc["numeric"][:20], "eigenspaces": eig,
            "stochastic": stoch, "n_numeric_leaves": acc["n_leaves"], "n_values": acc["n_values"],
            "worst_tolerance_ratio": acc["worst_ratio"], "worst_path": acc["worst_path"]}

def full_outputs(job: dict[str, Any], loader=None) -> Any:
    """A job's outputs with externalized content restored (by ``loader``) or replaced by its digest."""
    res = job.get("result") or {}
    outs = res.get("outputs")
    if not isinstance(outs, dict) or "$artifact" not in outs:
        return outs
    aid = outs["$artifact"]
    if loader is not None:
        return json.loads(loader(aid))
    sha = next((x.get("sha256") for x in res.get("artifacts") or [] if x.get("id") == aid), None)
    return {"$artifact_sha256": sha} if sha else {"$artifact_unresolved": aid}


def compare_runs(a: dict[str, Any], b: dict[str, Any], pol: ComparePolicy = DEFAULT, digest_of=None,
                 loader=None) -> dict[str, Any]:
    """Compare two job records (``a`` original, ``b`` rerun). ``loader(artifact_id) -> bytes`` restores
    externalized outputs so large arrays are compared by value, not only by digest."""
    base = {"policy": pol.id, "policy_detail": pol.describe(), "a": a.get("id"), "b": b.get("id")}
    for name, j in (("a", a), ("b", b)):
        if j.get("status") != "succeeded":
            return {**base, "comparable": False, "reason": f"execution {name} ({j.get('id')}) is {j.get('status')}"}
        if (j.get("result") or {}).get("outputs") is None:
            return {**base, "comparable": False, "reason": f"execution {name} ({j.get('id')}) has no outputs"}
    ea, eb = _env(a), _env(b)
    cached = [x.get("id") for x in (a, b) if x.get("cached_from") or (x.get("result") or {}).get("cached")]
    same_source = a.get("id") == b.get("id") or b.get("cached_from") == a.get("id") or a.get("cached_from") == b.get("id") \
        or (a.get("cached_from") and a.get("cached_from") == b.get("cached_from"))
    out = compare_outputs(full_outputs(a, loader), full_outputs(b, loader), pol, digest_of)
    return {**base, "comparable": True, "environment_match": ea == eb,
            "environment_differences": {k: (ea[k], eb[k]) for k in ea if ea[k] != eb[k]},
            "seed": {"a": (a.get("request") or {}).get("seed"), "b": (b.get("request") or {}).get("seed")},
            # generators created without a seed: such a run is one random draw, so a rerun is not expected to match
            "unseeded_random_draws": {n: int((((j.get("result") or {}).get("provenance") or {})
                                               .get("unseeded_random_draws")) or 0) for n, j in (("a", a), ("b", b))},
            "independent_replication": not cached and not same_source,
            "independence_reason": ("cache hit: " + ", ".join(map(str, cached))) if cached else
            ("same producing run" if same_source else "distinct executions, no cache"),
            **{k: v for k, v in out.items() if k != "policy"}}

def verdict(c: dict[str, Any]) -> str:
    """One-word summary for tables; the full record is always kept alongside."""
    if not c.get("comparable"):
        return "not_comparable"
    if c["exact_content_match"]:
        return "exact"
    if c["numerical_agreement"] and c["statistical_agreement"] in ("passed", "not_applicable"):
        return "numerically_equivalent"
    return "different"
