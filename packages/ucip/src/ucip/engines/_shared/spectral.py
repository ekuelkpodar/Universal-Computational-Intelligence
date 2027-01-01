"""Graph spectra in dense, partial (sparse) and automatic modes (roadmap M4). Not an engine.

Operators (all symmetric after the declared policies are applied):

* ``adjacency``  A (weighted, as given)
* ``laplacian``  L = D - A, with D the weighted degree
* ``normalized_laplacian``  Ln = I - D^-1/2 A D^-1/2 on non-isolated nodes; an isolated node contributes a zero
  row and column, hence eigenvalue 0 (the convention of Chung 1997)

Policies (never applied silently; each is recorded in the output):

* **directed**: ``refuse`` (default) | ``symmetrize_sum`` (A + A^T) | ``symmetrize_mean`` ((A + A^T)/2).
  Directed spectra need non-symmetric solvers and are out of scope here.
* **signed** (negative weights): ``refuse`` (default for Laplacians) | ``signed`` (Kunegis et al. 2010 signed
  Laplacian, D = diag(sum |w|), which is PSD) | ``absolute`` (use |w|). Adjacency spectra accept signed
  weights as given.
* **components weight policy**: an edge counts toward connectivity when its weight is non-zero; zero-weight
  edges are recorded as absent. Components are computed directly (``scipy.sparse.csgraph``), never inferred
  from a numerically zero eigenvalue count.

Partial mode never materializes a dense matrix. Extremal eigenvalues come from ARPACK Lanczos (``eigsh``);
the smallest Laplacian eigenvalues come from shift-invert about a negative shift (the factorized matrix
L - sigma I is positive definite). Each returned eigenpair carries its residual ||M v - lambda v||.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as sla

from ucip.core.errors import InputValidationError

OPERATORS = ("adjacency", "laplacian", "normalized_laplacian")
# docs/validation/graph_spectral (4 CPUs, OpenBLAS): at n <= 1500 dense and partial solve times are within ~2x
# either way; above it partial is 3-4x faster on modular graphs, similar on heterogeneous ones, and always uses far
# less memory (dense peak grows as ~5 n^2 doubles). Partial is slow on tiny spectral gaps (paths), where auto falls
# back to dense up to AUTO_DENSE_RETRY_MAX_N.
DENSE_AUTO_MAX_N = 1500
AUTO_DENSE_RETRY_MAX_N = 4000  # auto mode recomputes densely (recorded) when ARPACK does not converge up to here
DENSE_HARD_MAX_N = 12_000
DEFAULT_MAXITER = 3000  # bounded: tiny spectral gaps are reported as nonconvergence, not run without limit
SMALL_COMPONENT_DENSE = 200  # components up to this size are solved exactly on their own (small) block


@dataclass
class SpectralRequest:
    operators: tuple[str, ...] = ("adjacency", "laplacian", "normalized_laplacian")
    k: int = 20
    mode: str = "auto"  # auto | dense | partial
    which_adjacency: tuple[str, ...] = ("largest_algebraic", "smallest_algebraic", "largest_magnitude")
    want_fiedler: bool = True
    want_vectors: bool = False
    tol: float = 1e-10
    maxiter: int | None = None  # ARPACK restarts per solve; None = DEFAULT_MAXITER
    laplacian_ends: tuple[str, ...] = ("smallest", "largest")
    seed: int = 0
    memory_budget_mb: float = 1024.0
    directed_policy: str = "refuse"
    signed_policy: str = "refuse"
    degenerate_tol: float = 1e-8


@dataclass
class SpectralResult:
    outputs: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    checks: list[tuple[str, bool, Any, str]] = field(default_factory=list)


def _to_symmetric(A: sparse.csr_matrix, directed: bool, req: SpectralRequest, res: SpectralResult) -> sparse.csr_matrix:
    asym = abs(A - A.T)
    is_sym = asym.nnz == 0 or float(asym.max()) <= 1e-12 * max(1.0, float(abs(A).max()))
    if directed or not is_sym:
        if req.directed_policy == "refuse":
            raise InputValidationError("directed (non-symmetric) adjacency: spectra here are for symmetric operators. "
                                       "Set directed_policy to 'symmetrize_sum' or 'symmetrize_mean' to analyse "
                                       "A + A^T or (A + A^T)/2 explicitly")
        A = A + A.T if req.directed_policy == "symmetrize_sum" else (A + A.T) * 0.5
        res.warnings.append(f"Directed input symmetrized by policy '{req.directed_policy}'.")
    return sparse.csr_matrix(A)


def memory_estimate(n: int, nnz: int, mode: str, n_ops: int, k: int, want_vectors: bool) -> dict[str, float]:
    """Bytes the computation needs, estimated before anything is allocated."""
    if mode == "dense":
        per = 8.0 * n * n
        # dense copy + eigenvectors + LAPACK syevd workspace (~2 n^2) + operator construction: calibrated against
        # peak RSS in benchmarks/graph_spectral (about 5 n^2 doubles above the interpreter baseline)
        peak = 5 * per
        return {"mode": "dense", "peak_bytes": peak, "per_matrix_bytes": per}
    ncv = min(n, max(2 * k + 1, 20))
    csr = nnz * 12.0 + (n + 1) * 4.0
    lanczos = 8.0 * n * ncv
    # shift-invert factorization fill is data dependent; budget 10x nnz as a conservative estimate
    factor = 10 * nnz * 12.0
    vecs = 8.0 * n * k if want_vectors else 0.0
    return {"mode": "partial", "peak_bytes": 3 * csr + lanczos + factor + vecs, "ncv": ncv, "csr_bytes": csr}


def choose_mode(n: int, nnz: int, req: SpectralRequest) -> tuple[str, str]:
    if req.mode in ("dense", "partial"):
        return req.mode, "requested"
    if n <= DENSE_AUTO_MAX_N:
        return "dense", (f"n={n} <= {DENSE_AUTO_MAX_N}: the exact full spectrum is cheap at this size (benchmark "
                         "crossover: partial is not reliably faster below it)")
    if 2 * req.k + 2 >= n:
        return "dense", f"2k+2={2 * req.k + 2} >= n={n}: partial solvers need k well below n"
    return "partial", (f"n={n} > {DENSE_AUTO_MAX_N} and k={req.k} << n: sparse partial eigensolver (dense memory "
                       "grows as n^2; benchmark crossover in docs/validation/graph_spectral)")


def _residuals(M, vals: np.ndarray, vecs: np.ndarray) -> list[float]:
    if vecs.size == 0:
        return []
    R = M @ vecs - vecs * vals[None, :]
    return [float(x) for x in np.linalg.norm(R, axis=0)]


def _clusters(vals: np.ndarray, tol: float) -> list[int]:
    if vals.size == 0:
        return []
    out, run = [], 1
    for i in range(1, vals.size):
        if abs(vals[i] - vals[i - 1]) <= tol * max(1.0, abs(vals[i - 1])):
            run += 1
        else:
            out.append(run)
            run = 1
    out.append(run)
    return out


def _operators(A: sparse.csr_matrix, req: SpectralRequest, res: SpectralResult) -> dict[str, sparse.csr_matrix]:
    n = A.shape[0]
    neg = A.nnz and float(A.data.min()) < 0
    ops: dict[str, sparse.csr_matrix] = {}
    if "adjacency" in req.operators:
        ops["adjacency"] = A
    if neg and any(o in req.operators for o in ("laplacian", "normalized_laplacian")):
        if req.signed_policy == "refuse":
            raise InputValidationError("negative edge weights: the Laplacian D - A is then not positive semidefinite. "
                                       "Set signed_policy to 'signed' (D = diag(sum |w|)) or 'absolute' (|w|)")
        res.warnings.append(f"Negative weights handled by signed_policy '{req.signed_policy}'.")
    Aw = abs(A) if neg and req.signed_policy == "absolute" else A
    deg = np.asarray(abs(Aw).sum(axis=1)).ravel() if neg and req.signed_policy == "signed" else np.asarray(Aw.sum(axis=1)).ravel()
    if "laplacian" in req.operators:
        ops["laplacian"] = sparse.csr_matrix(sparse.diags(deg) - Aw)
    if "normalized_laplacian" in req.operators:
        with np.errstate(divide="ignore"):
            dinv = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
        Dn = sparse.diags(dinv)
        ops["normalized_laplacian"] = sparse.csr_matrix(sparse.diags((deg > 0).astype(float)) - Dn @ Aw @ Dn)
    res.outputs["degree"] = deg
    res.outputs["n"] = n
    return ops


def _dense_eig(M: sparse.csr_matrix, vectors: bool):
    D = M.toarray()
    if vectors:
        return np.linalg.eigh(D)
    return np.linalg.eigvalsh(D), None


def _eigsh(M, k, which, req, sigma=None, OPinv=None):
    n = M.shape[0]
    v0 = np.random.default_rng(req.seed).standard_normal(n)
    kw: dict[str, Any] = {"k": k, "tol": req.tol, "v0": v0, "maxiter": req.maxiter or DEFAULT_MAXITER,
                          "return_eigenvectors": True}
    try:
        if sigma is not None:
            vals, vecs = sla.eigsh(M, sigma=sigma, which="LM", OPinv=OPinv, **kw)
        else:
            vals, vecs = sla.eigsh(M, which=which, **kw)
        return np.asarray(vals), np.asarray(vecs), None
    except sla.ArpackNoConvergence as exc:
        return np.asarray(exc.eigenvalues), np.asarray(exc.eigenvectors).reshape(n, -1), str(exc)


def _partial(M: sparse.csr_matrix, k: int, which: str, req: SpectralRequest, sigma: float | None = None):
    """k extremal eigenpairs (values ascending, vectors, info), with multiplicities verified by deflation.

    Single-vector Lanczos can return one copy of a repeated eigenvalue with a tiny residual, so residuals alone
    cannot reveal a missed copy. After the first solve, the found eigenvectors V are deflated (M + c V V^T for
    the smallest end, M - c V V^T for the largest; shift-invert uses the Woodbury identity on the existing
    factorization) and the solve is repeated. A deflated eigenvalue inside the found range is a missed copy: it
    is merged in and the loop repeats (at most 4 rounds). ``multiplicity_verified`` is true when a round finds
    nothing new inside the range.
    """
    n = M.shape[0]
    t0 = time.perf_counter()
    smallest = sigma is not None or which == "SA"
    info: dict[str, Any] = {"solver": "scipy.sparse.linalg.eigsh (ARPACK)" + (" shift-invert" if sigma is not None else ""),
                            "which": which, "k": k, "tol": req.tol, "maxiter": req.maxiter or DEFAULT_MAXITER,
                            "seed": req.seed}
    lu = None
    if sigma is not None:
        info["shift_invert_sigma"] = sigma
        lu = sla.splu((M - sigma * sparse.identity(n, format="csr")).tocsc())
        OPinv = sla.LinearOperator((n, n), matvec=lu.solve, dtype=float)
        vals, vecs, err = _eigsh(M, k, which, req, sigma=sigma, OPinv=OPinv)
    else:
        vals, vecs, err = _eigsh(M, k, which, req)
    if err:
        info.update(converged=int(len(vals)), nonconvergence=err, multiplicity_verified=False)
    else:
        c = 2.0 * float(abs(M).sum(axis=1).max()) + 1.0  # exceeds the spectral radius (Gershgorin)
        rounds, verified = 0, False
        while rounds < 4:
            rounds += 1
            V = vecs
            sgn = 1.0 if smallest else -1.0
            Md = sla.LinearOperator((n, n), matvec=lambda x, V=V, sgn=sgn: M @ x + sgn * c * (V @ (V.T @ x)),
                                   dtype=float)
            if lu is not None:
                BiV = np.column_stack([lu.solve(V[:, j]) for j in range(V.shape[1])])
                core = np.linalg.inv(np.eye(V.shape[1]) / c + V.T @ BiV)

                def wood(b, BiV=BiV, core=core, V=V):
                    y = lu.solve(b)
                    return y - BiV @ (core @ (V.T @ y))

                w, W, e2 = _eigsh(Md, k, which, req, sigma=sigma, OPinv=sla.LinearOperator((n, n), matvec=wood,
                                                                                           dtype=float))
            else:
                w, W, e2 = _eigsh(Md, k, which, req)
            if e2:
                info["verification_nonconvergence"] = e2
                break
            edge = vals.max() if smallest else vals.min()
            tol_v = 1e-9 * max(1.0, abs(edge))
            inside = w <= edge + tol_v if smallest else w >= edge - tol_v
            if not inside.any():
                verified = True
                break
            allv = np.concatenate([vals, w[inside]])
            allV = np.column_stack([vecs, W[:, inside]])
            o = np.argsort(allv)
            o = o[:k] if smallest else o[-k:]
            vals, vecs = allv[o], allV[:, o]
        info.update(converged=int(len(vals)), multiplicity_verified=verified, verification_rounds=rounds)
    info["seconds"] = time.perf_counter() - t0
    o = np.argsort(vals)
    return vals[o], vecs[:, o], info


def _partial_by_component(M: sparse.csr_matrix, labels: np.ndarray, k: int, which: str, req: SpectralRequest,
                          sigma_scale: float | None, small_dense: int):
    """k extremal eigenpairs of a block-diagonal operator, solved per connected component and merged.

    Single-vector Lanczos sees one copy of an eigenvalue shared by several components (exact arithmetic), so a
    disconnected graph is never handed to ARPACK whole. Isolated nodes are exact (eigenvalue M[i, i]); components
    of at most ``small_dense`` nodes use dense eigh on their own block, larger ones ARPACK on their block.
    """
    n = M.shape[0]
    order = np.argsort(labels, kind="stable")
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    groups = np.split(order, bounds)
    vals_all, vec_rows, vec_cols, vec_data, infos = [], [], [], [], []
    col = 0
    diag = M.diagonal()
    for idx in groups:
        if idx.size == 1:
            vals_all.append(np.array([diag[idx[0]]]))
            vec_rows.append(idx)
            vec_cols.append(np.array([col]))
            vec_data.append(np.array([1.0]))
            col += 1
            continue
        sub = M[idx][:, idx]
        kk = min(k, idx.size)
        if idx.size <= small_dense or 2 * kk + 2 >= idx.size:
            w, V = np.linalg.eigh(sub.toarray())
            smallest = which == "SA" or sigma_scale is not None  # shift-invert about a negative shift = smallest
            sel = np.arange(kk) if smallest else np.arange(idx.size - kk, idx.size)
            w, V = w[sel], V[:, sel]
            infos.append({"solver": "numpy.linalg.eigh (component block)", "size": int(idx.size), "k": int(kk),
                          "converged": int(kk)})
        else:
            sig = None if sigma_scale is None else sigma_scale
            w, V, info = _partial(sub, kk, which if sig is None else "LM", req, sigma=sig)
            info["size"] = int(idx.size)
            infos.append(info)
        vals_all.append(w)
        r, c = np.nonzero(np.ones_like(V, dtype=bool))
        vec_rows.append(idx[r])
        vec_cols.append(col + c)
        vec_data.append(V[r, c])
        col += V.shape[1]
    vals = np.concatenate(vals_all)
    Vs = sparse.csc_matrix((np.concatenate(vec_data), (np.concatenate(vec_rows), np.concatenate(vec_cols))),
                           shape=(n, col))
    o = np.argsort(vals, kind="stable")
    o = o[:k] if which == "SA" or sigma_scale is not None else o[-k:]
    vecs = Vs[:, o].toarray()
    agg = {"solver": "per-component (exact merge across components)", "n_components": len(groups), "parts": infos[:50],
           "converged": int(sum(i.get("converged", 0) for i in infos) + sum(1 for g in groups if g.size == 1)),
           "k": int(k), "which": which}
    bad = [i for i in infos if i.get("nonconvergence")]
    if bad:
        agg["nonconvergence"] = f"{len(bad)} component solve(s) did not converge"
        agg["converged"] = min(agg["converged"], k - 1)
    return vals[o], vecs, agg


def spectra(A_in: sparse.spmatrix, req: SpectralRequest, *, directed: bool = False, check_cancel=None) -> SpectralResult:
    """Compute the requested spectra of a graph given as a sparse adjacency matrix (CSR).

    In ``auto`` mode a partial solve that does not converge is recomputed densely when the graph is small enough
    (``AUTO_DENSE_RETRY_MAX_N``) and the dense estimate fits the budget. The switch and its cause are recorded in
    ``mode_reason`` and ``escalated_from``; an explicit ``partial`` request is never changed.
    """
    res = _spectra(A_in, req, directed=directed, check_cancel=check_cancel)
    failed = [c for c in res.checks if c[0].endswith("_converged") and not c[1]]
    n = res.outputs["n"]
    if req.mode == "auto" and res.outputs["mode"] == "partial" and failed and n <= AUTO_DENSE_RETRY_MAX_N:
        import dataclasses

        est = memory_estimate(n, 0, "dense", 1, req.k, True)
        if est["peak_bytes"] <= req.memory_budget_mb * 2**20:
            dense = _spectra(A_in, dataclasses.replace(req, mode="dense"), directed=directed, check_cancel=check_cancel)
            dense.outputs["mode_reason"] = (f"auto chose partial, ARPACK did not converge ({', '.join(c[0] for c in failed)}); "
                                            f"recomputed with the exact dense solver (n={n} <= {AUTO_DENSE_RETRY_MAX_N})")
            dense.outputs["escalated_from"] = {"mode": "partial", "failed_checks": [c[0] for c in failed],
                                               "warnings": res.warnings}
            dense.warnings.insert(0, "Partial solve did not converge; result recomputed with the dense solver.")
            return dense
    return res


def _spectra(A_in: sparse.spmatrix, req: SpectralRequest, *, directed: bool = False, check_cancel=None) -> SpectralResult:
    res = SpectralResult()
    A = sparse.csr_matrix(A_in, dtype=float)
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise InputValidationError(f"adjacency must be square, got {A.shape}")
    if A.nnz and not np.all(np.isfinite(A.data)):
        raise InputValidationError("non-finite edge weight")
    unknown = set(req.operators) - set(OPERATORS)
    if unknown:
        raise InputValidationError(f"unknown operators {sorted(unknown)}; choose from {OPERATORS}")
    A.setdiag(A.diagonal())  # canonical
    A.eliminate_zeros()  # weight policy: zero-weight edges are absent
    A = _to_symmetric(A, directed, req, res)
    mode, reason = choose_mode(n, A.nnz, req)
    est = memory_estimate(n, A.nnz, mode, len(req.operators), req.k, req.want_vectors)
    budget = req.memory_budget_mb * 1024 * 1024
    res.outputs.update(mode=mode, mode_reason=reason, memory_estimate=est, memory_budget_bytes=budget,
                       policies={"directed": req.directed_policy, "signed": req.signed_policy,
                                 "components_weight": "edge counts iff weight != 0",
                                 "isolated_nodes": "zero row/column in every operator (eigenvalue 0)"})
    if est["peak_bytes"] > budget:
        raise InputValidationError(f"{mode} spectra need about {est['peak_bytes'] / 2**20:.0f} MiB, over the budget of "
                                   f"{req.memory_budget_mb:.0f} MiB; refused before allocation"
                                   + ("; use mode='partial'" if mode == "dense" else "; lower k or raise the budget"))
    if mode == "dense" and n > DENSE_HARD_MAX_N:
        raise InputValidationError(f"dense mode is limited to {DENSE_HARD_MAX_N} nodes; use mode='partial'")
    if mode == "partial" and 2 * req.k + 2 >= n:
        raise InputValidationError(f"partial mode needs 2k+2 < n (k={req.k}, n={n}); use mode='dense' for k near n")

    # components: direct, from the sparsity pattern
    t0 = time.perf_counter()
    n_comp, labels = csgraph.connected_components(A != 0, directed=False)
    res.outputs["n_components"] = int(n_comp)
    res.outputs["component_labels"] = labels
    iso = np.asarray((A != 0).sum(axis=1)).ravel() == 0
    res.outputs["n_isolated"] = int(iso.sum())
    timings = {"components_s": time.perf_counter() - t0}
    ops = _operators(A, req, res)
    k = min(req.k, n)
    spectra_out: dict[str, Any] = {}
    for name, M in ops.items():
        if check_cancel:
            check_cancel()
        t0 = time.perf_counter()
        entry: dict[str, Any] = {}
        if mode == "dense":
            vecs_needed = req.want_vectors or (name == "laplacian" and req.want_fiedler)
            vals, vecs = _dense_eig(M, vecs_needed)
            entry["exact_full_spectrum"] = True
            entry["n_eigenvalues"] = int(n)
            entry["smallest"] = vals[:k]
            entry["largest"] = vals[-k:]
            if vecs is not None:
                entry["residuals_smallest"] = _residuals(M, vals[:k], vecs[:, :k])
                entry["residuals_largest"] = _residuals(M, vals[-k:], vecs[:, -k:])
                entry["_vecs_small"] = vecs[:, : max(k, 3)]
            else:
                entry["residuals_smallest"] = entry["residuals_largest"] = None
            entry["_all"] = vals
            if name == "adjacency":
                entry["largest_magnitude"] = float(np.max(np.abs(vals))) if n else 0.0
                entry["energy"] = float(np.abs(vals).sum())
            entry["solver"] = {"solver": "numpy.linalg.eigh (LAPACK syevd)", "exact": True}
        else:
            entry["exact_full_spectrum"] = False
            info = []
            def part(kk, which, sigma=None, M=M):
                if n_comp > 1:
                    return _partial_by_component(M, labels, kk, which, req, sigma, SMALL_COMPONENT_DENSE)
                return _partial(M, kk, which, req, sigma=sigma)

            if name == "adjacency":
                if "largest_algebraic" in req.which_adjacency:
                    v, V, i = part(k, "LA")
                    entry["largest"], entry["residuals_largest"] = v, _residuals(M, v, V)
                    info.append(i)
                if "smallest_algebraic" in req.which_adjacency:
                    v, V, i = part(k, "SA")
                    entry["smallest"], entry["residuals_smallest"] = v, _residuals(M, v, V)
                    info.append(i)
                if "largest_magnitude" in req.which_adjacency:
                    if n_comp > 1:  # per component, the larger of |largest| and |smallest|
                        a, _, i = part(1, "LA")
                        b, _, j = part(1, "SA")
                        lm = max(_amax(a, float("nan")), _amax(b, float("nan")))
                        entry["largest_magnitude"] = lm if math.isfinite(lm) else None
                        info += [i, j]
                    else:
                        v, V, i = _partial(M, 1, "LM", req)
                        lm = _amax(v, float("nan"))
                        entry["largest_magnitude"] = lm if math.isfinite(lm) else None
                        entry["residual_largest_magnitude"] = _residuals(M, v, V)
                        info.append(i)
                entry["energy"] = None
                entry["energy_note"] = ("graph energy (sum of |eigenvalues|) needs the full spectrum; partial mode "
                                        "does not report it")
            else:
                if "largest" in req.laplacian_ends:
                    vmax, Vmax, i1 = part(k, "LA")
                    entry.update(largest=vmax, residuals_largest=_residuals(M, vmax, Vmax))
                    info.append(i1)
                if "smallest" in req.laplacian_ends or (req.want_fiedler and name == "laplacian"):
                    # smallest via shift-invert about a small negative shift: M - sigma I is positive definite
                    # (both Laplacians are PSD); the shift is scaled by the Gershgorin bound
                    g = float(abs(M).sum(axis=1).max()) if M.nnz else 1.0
                    vmin, Vmin, i2 = part(k, "LM", sigma=-1e-6 * max(1.0, g))
                    entry.update(smallest=vmin, residuals_smallest=_residuals(M, vmin, Vmin))
                    entry["_vecs_small"] = Vmin
                    info.append(i2)
            entry["solver"] = info
            entry["n_eigenvalues"] = int(sum(len(np.atleast_1d(entry.get(x, []))) for x in ("smallest", "largest")))
            for i in info:
                if i.get("nonconvergence"):
                    res.warnings.append(f"{name}: ARPACK did not converge for which={i['which']} "
                                        f"({i['converged']}/{i['k']} pairs)")
                    res.checks.append((f"{name}_{i['which']}_converged", False, i.get("nonconvergence"), "error"))
        timings[f"{name}_s"] = time.perf_counter() - t0
        for side in ("smallest", "largest"):
            if side in entry:
                entry[f"clusters_{side}"] = _clusters(np.asarray(entry[side]), req.degenerate_tol)
        spectra_out[name] = entry
    res.outputs["spectra"] = spectra_out
    res.outputs["timings"] = timings
    _derived(res, req, n)
    return res


def _amax(x, default: float = 1.0) -> float:
    a = np.abs(np.asarray(x, float))
    return float(a.max()) if a.size else default


def _derived(res: SpectralResult, req: SpectralRequest, n: int) -> None:
    sp = res.outputs["spectra"]
    o = res.outputs
    tol = req.degenerate_tol
    if "laplacian" in sp:
        L = sp["laplacian"]
        small = np.asarray(L["_all"] if L["exact_full_spectrum"] else L.get("smallest", []))
        o["algebraic_connectivity"] = float(small[1]) if small.size > 1 else 0.0
        zero_tol = 1e-8 * max(1.0, _amax(L.get("largest", [])), float(np.max(res.outputs["degree"], initial=0.0)))
        n_zero = int(np.sum(np.abs(small) < zero_tol))
        o["n_zero_laplacian_eigenvalues_found"] = n_zero
        if L["exact_full_spectrum"]:
            res.checks.append(("zero_eigs_equal_components", n_zero == o["n_components"],
                               {"zero_eigenvalues": n_zero, "components": o["n_components"]}, "error"))
        else:
            expect = min(o["n_components"], small.size)
            res.checks.append(("zero_eigs_consistent_with_components", n_zero == expect,
                               {"zero_eigenvalues_among_computed": n_zero, "components": o["n_components"],
                                "computed": int(small.size)}, "warning"))
        res.checks.append(("laplacian_psd", bool(small.size == 0 or small[0] > -zero_tol),
                           float(small[0]) if small.size else None, "error"))
        vecs = L.get("_vecs_small")
        if req.want_fiedler and vecs is not None and small.size > 1 and n > 1:
            mult = 1
            while 1 + mult < small.size and abs(small[1 + mult] - small[1]) <= max(tol, tol * abs(small[1])):
                mult += 1
            gap = float(small[2] - small[1]) if small.size > 2 else None
            o["fiedler"] = {"vector": vecs[:, 1], "eigenvalue": float(small[1]), "multiplicity_at_least": mult,
                            "gap_to_next": gap,
                            "unique": mult == 1 and (gap is None or gap > tol * max(1.0, abs(small[1]))),
                            "meaning": ("component indicator: the graph is disconnected (algebraic connectivity 0)"
                                        if o["n_components"] > 1 else "Fiedler vector of a connected graph")}
            if mult > 1 or (gap is not None and gap <= tol * max(1.0, abs(small[1]))):
                res.warnings.append(f"Fiedler vector is not unique (lambda_2 repeated or gap {gap}); any vector in "
                                    "the eigenspace is equally valid. Compare eigenspaces, not vectors.")
    if "adjacency" in sp:
        A = sp["adjacency"]
        o["spectral_radius"] = A.get("largest_magnitude")
        lg = np.asarray(A.get("largest", []))
        o["spectral_gap_adjacency"] = float(lg[-1] - lg[-2]) if lg.size > 1 else None
        o["graph_energy"] = A.get("energy")
    if "normalized_laplacian" in sp:
        N = sp["normalized_laplacian"]
        vals = np.concatenate([np.atleast_1d(np.asarray(N.get(x, []), float)) for x in ("smallest", "largest")])
        if vals.size:
            res.checks.append(("normalized_laplacian_in_0_2", bool(vals.min() > -1e-8 and vals.max() < 2 + 1e-8),
                               {"min": float(vals.min()), "max": float(vals.max())}, "error"))
    worst = 0.0
    for e in sp.values():
        for key in ("residuals_smallest", "residuals_largest"):
            r = e.get(key)
            if r:
                worst = max(worst, max(r))
    o["max_residual"] = worst
    norm = max([1.0] + [_amax(e.get(x, []), 0.0) for e in sp.values() for x in ("smallest", "largest")])
    res.checks.append(("eigenpair_residuals_small", worst <= 1e-6 * norm, {"max_residual": worst, "scale": norm},
                       "warning" if not math.isfinite(worst) else "error"))
