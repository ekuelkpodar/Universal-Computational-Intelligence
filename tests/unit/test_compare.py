"""M3: the shared run comparator (structure before tolerance, eigenspaces, distributions, artifacts, independence)."""

import numpy as np
from ucip.evidence import compare as C


def _job(jid, outputs, status="succeeded", **kw):
    return {"id": jid, "status": status, "result": {"outputs": outputs}, "request": {"seed": kw.pop("seed", 0)}, **kw}


def test_exact_and_tolerance():
    a = _job("a", {"x": [1.0, 2.0, 3.0], "name": "m"})
    assert C.verdict(C.compare_runs(a, _job("b", {"x": [1.0, 2.0, 3.0], "name": "m"}))) == "exact"
    near = C.compare_runs(a, _job("b", {"x": [1.0, 2.0, 3.0 + 1e-12], "name": "m"}))
    assert not near["exact_content_match"] and near["numerical_agreement"]
    far = C.compare_runs(a, _job("b", {"x": [1.0, 2.0, 3.001], "name": "m"}))
    assert C.verdict(far) == "different" and far["numeric_issues"][0]["path"] == "x"


def test_structure_checked_before_tolerance():
    a = _job("a", {"x": [[1.0, 2.0], [3.0, 4.0]], "states": ["x", "y"], "q": {"value": 1.0, "units": "m"}})
    shape = C.compare_runs(a, _job("b", {"x": [1.0, 2.0, 3.0, 4.0], "states": ["x", "y"], "q": {"value": 1.0, "units": "m"}}))
    assert any(i["issue"] == "shape differs" for i in shape["structure_issues"]) and not shape["numerical_agreement"]
    order = C.compare_runs(a, _job("b", {"x": [[1.0, 2.0], [3.0, 4.0]], "states": ["y", "x"], "q": {"value": 1.0, "units": "m"}}))
    assert any(i["issue"] == "coordinate order differs" for i in order["structure_issues"])
    units = C.compare_runs(a, _job("b", {"x": [[1.0, 2.0], [3.0, 4.0]], "states": ["x", "y"], "q": {"value": 1.0, "units": "km"}}))
    assert any(i["issue"] == "units differ" for i in units["structure_issues"]) and not units["numerical_agreement"]
    # mapping key order is not semantic (JSONB reorders keys)
    reordered = _job("b", {"q": {"units": "m", "value": 1.0}, "states": ["x", "y"], "x": [[1.0, 2.0], [3.0, 4.0]]})
    assert C.verdict(C.compare_runs(a, reordered)) == "exact"


def test_finite_masks():
    a = _job("a", {"x": [1.0, None, 3.0]})
    b = _job("b", {"x": [1.0, 2.0, 3.0]})
    r = C.compare_runs(a, b)
    assert any(i["issue"] == "finite masks differ" for i in r["structure_issues"]) and not r["numerical_agreement"]
    inf = C.compare_runs(_job("a", {"x": [float("inf")]}), _job("b", {"x": [float("-inf")]}))
    assert not inf["numerical_agreement"]


def test_repeated_eigenspace_compared_by_projector():
    vals = [1.0, 1.0, 3.0]
    va = np.eye(3)
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    vb = va @ rot  # another orthonormal basis of the repeated eigenspace
    pol = C.ComparePolicy(eigen=(("values", "vectors"),))
    r = C.compare_runs(_job("a", {"values": vals, "vectors": va.tolist()}), _job("b", {"values": vals, "vectors": vb.tolist()}),
                       pol)
    assert r["numerical_agreement"] and r["eigenspaces"][0]["agree"] and r["eigenspaces"][0]["clusters"] == [2, 1]
    # elementwise comparison would have failed
    assert not C.compare_runs(_job("a", {"v": va.tolist()}), _job("b", {"v": vb.tolist()}))["numerical_agreement"]
    wrong = np.eye(3)[:, [0, 2, 1]]  # mixes the eigenspaces
    r2 = C.compare_runs(_job("a", {"values": vals, "vectors": va.tolist()}),
                        _job("b", {"values": vals, "vectors": wrong.tolist()}), pol)
    assert not r2["numerical_agreement"]


def test_stochastic_outputs_use_prespecified_distribution_checks():
    rng = np.random.default_rng(0)
    pol = C.ComparePolicy(stochastic=("samples",))
    a = _job("a", {"samples": rng.normal(0, 1, 500).tolist(), "n": 500})
    same = _job("b", {"samples": rng.normal(0, 1, 500).tolist(), "n": 500})
    shifted = _job("c", {"samples": rng.normal(0.8, 1, 500).tolist(), "n": 500})
    assert C.compare_runs(a, same, pol)["statistical_agreement"] == "passed"
    assert C.compare_runs(a, shifted, pol)["statistical_agreement"] == "failed"
    assert C.verdict(C.compare_runs(a, shifted, pol)) == "different"


def test_artifact_digest_independent_of_storage_uri():
    sha = "ab" * 32
    a = _job("a", {"array": {"artifact_id": "art_111111", "uri": f"ucip-artifact://{sha}", "sha256": sha, "shape": [10]}})
    b = _job("b", {"array": {"artifact_id": "art_222222", "uri": "s3://bucket/moved/array.npy", "sha256": sha, "shape": [10]}})
    assert C.verdict(C.compare_runs(a, b)) == "exact"
    c = _job("c", {"array": {"artifact_id": "art_333333", "uri": "s3://bucket/x", "sha256": "cd" * 32, "shape": [10]}})
    assert C.verdict(C.compare_runs(a, c)) == "different"


def test_two_missing_digests_never_compare_equal():
    a = _job("a", {"array": {"artifact_id": "art_111111"}})
    b = _job("b", {"array": {"artifact_id": "art_222222"}})
    r = C.compare_runs(a, b)
    assert not r["exact_content_match"] and not r["numerical_agreement"]
    assert "unresolved" in r["structure_issues"][0]["issue"]


def test_preconditions_and_independence():
    ok = _job("a", {"x": [1.0]})
    assert C.compare_runs(ok, _job("b", {"x": [1.0]}, status="failed"))["comparable"] is False
    assert C.compare_runs(ok, {"id": "b", "status": "succeeded", "result": {}})["comparable"] is False
    hit = _job("b", {"x": [1.0]}, cached_from="a")
    r = C.compare_runs(ok, hit)
    assert r["exact_content_match"] and r["independent_replication"] is False and "cache" in r["independence_reason"]
    assert C.compare_runs(ok, ok)["independent_replication"] is False
    assert C.compare_runs(ok, _job("b", {"x": [1.0]}))["independent_replication"] is True


def test_large_arrays_compare():
    x = np.linspace(0, 1, 300_000)
    a, b = _job("a", {"x": x.tolist()}), _job("b", {"x": (x + 1e-13).tolist()})
    r = C.compare_runs(a, b)
    assert r["numerical_agreement"] and r["n_values"] == 300_000
    y = x.copy()
    y[123_456] += 1e-3
    r2 = C.compare_runs(a, _job("c", {"x": y.tolist()}))
    assert r2["numeric_issues"][0]["n_outside"] == 1
