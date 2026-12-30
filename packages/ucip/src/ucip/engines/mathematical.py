"""Engine 01 — Mathematical Engine: linear algebra, tensors, factorization, polynomials, symbolic AD,
arbitrary precision and sparse matrices."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
import sympy as sp
from numpy.polynomial import Polynomial
from pydantic import Field
from scipy import linalg as sla
from scipy import sparse
from scipy.sparse import linalg as spla

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import BackendUnavailableError, InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array

MAX_DENSE_DIM = 2000
_EINSUM_RE = re.compile(r"^[a-zA-Z]*(,[a-zA-Z]*)*(->[a-zA-Z]*)?$")


def _matrix(a, name: str = "A", square: bool = False) -> np.ndarray:
    m = as_array(a, name, 2)
    if max(m.shape) > MAX_DENSE_DIM:
        raise InputValidationError(f"{name}: dimension {m.shape} exceeds {MAX_DENSE_DIM} for dense operations")
    if m.size == 0:
        raise InputValidationError(f"{name}: empty matrix")
    if square and m.shape[0] != m.shape[1]:
        raise InputValidationError(f"{name}: must be square, got shape {m.shape}")
    return m


def _rel(err: float, ref: np.ndarray) -> float:
    n = float(np.linalg.norm(ref))
    return err / n if n > 0 else err


class DecompInputs(Inputs):
    A: list[list[float]] = Field(..., description="dense real matrix (rows)")
    decomposition: Literal["eig", "eigh", "svd", "qr", "lu", "cholesky", "schur"] = "svd"


class PropertiesInputs(Inputs):
    A: list[list[float]]
    rank_tol: float | None = Field(None, gt=0, description="singular-value tolerance for rank; default max(m,n)*eps*s_max")


class EinsumInputs(Inputs):
    subscripts: str = Field(..., max_length=200, description="einsum subscripts, letters/commas/'->' only, e.g. 'ij,jk->ik'")
    operands: list[list | float] = Field(..., min_length=1, max_length=8, description="nested-list tensors")
    optimize: bool = True


class NMFInputs(Inputs):
    V: list[list[float]] = Field(..., description="non-negative data matrix (m x n)")
    rank: int = Field(2, ge=1, le=200)
    solver: Literal["multiplicative", "sklearn"] = "multiplicative"
    max_iter: int = Field(500, ge=1, le=20_000)
    tol: float = Field(1e-6, gt=0)


class PolyInputs(Inputs):
    coefficients: list[float] = Field(..., min_length=1, max_length=200,
                                      description="ascending order: c0 + c1 x + c2 x^2 + ...")
    operation: Literal["roots", "derivative", "integral", "multiply", "add", "evaluate", "divide"] = "roots"
    other: list[float] | None = Field(None, max_length=200, description="second polynomial (ascending) for multiply/add/divide")
    x: list[float] | None = Field(None, max_length=100_000, description="points for evaluate")
    order: int = Field(1, ge=1, le=20, description="derivative/integral order")


class SymbolicDiffInputs(Inputs):
    expressions: list[str] = Field(..., min_length=1, max_length=20, description="scalar function(s) of the variables")
    variables: list[str] = Field(..., min_length=1, max_length=20)
    at: dict[str, float] = Field(..., description="evaluation point")
    hessian: bool = True


class PrecisionInputs(Inputs):
    expression: str
    digits: int = Field(50, ge=1, le=1000)
    substitutions: dict[str, str] = Field({}, description="symbol -> exact value expression, e.g. {'x': '1/3'}")


class SparseInputs(Inputs):
    coo: dict[str, list[float]] = Field(..., description="{'row': [...], 'col': [...], 'data': [...], 'shape': [m, n]}")
    operation: Literal["stats", "matvec", "norm", "eigs", "svds"] = "stats"
    vector: list[float] | None = None
    k: int = Field(3, ge=1, le=100, description="number of eigen/singular values")
    which: Literal["LM", "SM", "LA", "SA"] = "LM"


def _coo(coo: dict[str, list[float]]) -> sparse.csr_matrix:
    try:
        shape = tuple(int(s) for s in coo["shape"])
        row = np.asarray(coo["row"], dtype=np.int64)
        col = np.asarray(coo["col"], dtype=np.int64)
        data = as_array(coo["data"], "coo.data", 1)
    except KeyError as exc:
        raise InputValidationError(f"coo missing key {exc}") from None
    if len(shape) != 2 or min(shape) < 1 or shape[0] * shape[1] > 10**12:
        raise InputValidationError(f"invalid sparse shape {shape}")
    if not (len(row) == len(col) == len(data)):
        raise InputValidationError("coo row/col/data must have equal length")
    if len(row) and (row.min() < 0 or col.min() < 0 or row.max() >= shape[0] or col.max() >= shape[1]):
        raise InputValidationError("coo indices out of bounds")
    return sparse.coo_matrix((data, (row, col)), shape=shape).tocsr()


def _nmf_multiplicative(V: np.ndarray, r: int, max_iter: int, tol: float, rng) -> tuple[np.ndarray, np.ndarray, int, bool]:
    m, n = V.shape
    scale = np.sqrt(V.mean() / r) if V.mean() > 0 else 1.0
    W = rng.random((m, r)) * scale + 1e-4
    H = rng.random((r, n)) * scale + 1e-4
    eps = 1e-12
    prev = np.inf
    for it in range(1, max_iter + 1):
        H *= (W.T @ V) / (W.T @ W @ H + eps)
        W *= (V @ H.T) / (W @ H @ H.T + eps)
        if it % 10 == 0:
            err = float(np.linalg.norm(V - W @ H))
            if np.isfinite(prev) and abs(prev - err) <= tol * max(prev, 1e-300):
                return W, H, it, True
            prev = err
    return W, H, max_iter, False


class MathematicalEngine(Engine):
    id = "mathematical"
    number = 1
    name = "Mathematical Engine"
    description = ("Core mathematics: dense linear algebra and matrix decompositions with reconstruction errors, "
                   "tensor contraction, non-negative matrix factorization, polynomial algebra, exact symbolic "
                   "gradients/Jacobians/Hessians evaluated numerically, arbitrary-precision evaluation and sparse "
                   "matrix analysis.")
    subsystem = "mathematical-foundations"
    domains = ["mathematics", "physics", "engineering", "data-science", "economics"]
    primary_packages = ["numpy", "scipy", "sympy", "mpmath"]
    optional_packages = ["scikit-learn", "jax", "tensorly", "opt_einsum"]
    data_modalities = ["matrices", "tensors", "polynomials", "expressions", "sparse-matrices"]
    assumptions = ["Inputs are real-valued; complex results (e.g. eigenvalues of non-symmetric matrices) are returned as {real, imag}."]
    limitations = [f"Dense operations are limited to matrices of dimension <= {MAX_DENSE_DIM}.",
                   "Automatic differentiation is symbolic (SymPy) rather than tape-based; very large expressions may be slow.",
                   "Tensor decompositions (CP/Tucker) are not provided."]
    planned = ["JAX automatic differentiation backend", "tensor decompositions (CP, Tucker via tensorly)",
               "complex-valued matrix input", "GPU linear algebra (CuPy)"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Matrix decompositions (SVD, QR, LU, Cholesky, eigh) of a reference SPD matrix reconstruct A to < 1e-10 "
                 "relative error; Hessian of a quadratic form equals the known matrix; pi evaluated to 100 digits.")

    # ------------------------------------------------------------------ linalg
    @algorithm("matrix_decomposition", inputs=DecompInputs,
               capabilities=["linear_algebra", "matrix_decomposition", "eigendecomposition", "svd"],
               backend="numpy.linalg / scipy.linalg", complexity="O(n^3)",
               assumptions=["cholesky and eigh require a symmetric (positive definite for cholesky) matrix"])
    def matrix_decomposition(self, p: DecompInputs, ctx) -> Out:
        """Factorize a dense matrix and report the reconstruction error of the factors."""
        A = _matrix(p.A)
        d = p.decomposition
        factors: dict[str, np.ndarray] = {}
        if d in ("eig", "eigh", "cholesky", "schur") and A.shape[0] != A.shape[1]:
            raise InputValidationError(f"{d} requires a square matrix")
        if d in ("eigh", "cholesky") and not np.allclose(A, A.T, atol=1e-12 * max(1.0, np.abs(A).max())):
            raise InputValidationError(f"{d} requires a symmetric matrix")
        if d == "svd":
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            recon = (U * s) @ Vt
            factors = {"U": U, "S": s, "Vt": Vt}
        elif d == "qr":
            Q, R = np.linalg.qr(A)
            recon = Q @ R
            factors = {"Q": Q, "R": R}
        elif d == "lu":
            P, L, U = sla.lu(A)
            recon = P @ L @ U
            factors = {"P": P, "L": L, "U": U}
        elif d == "cholesky":
            try:
                L = np.linalg.cholesky(A)
            except np.linalg.LinAlgError:
                raise InputValidationError("matrix is not positive definite; Cholesky failed") from None
            recon = L @ L.T
            factors = {"L": L}
        elif d == "eigh":
            w, V = np.linalg.eigh(A)
            recon = (V * w) @ V.T
            factors = {"eigenvalues": w, "eigenvectors": V}
        elif d == "schur":
            T, Z = sla.schur(A, output="real")
            recon = Z @ T @ Z.T
            factors = {"T": T, "Z": Z}
        else:  # eig
            w, V = np.linalg.eig(A)
            cond_v = float(np.linalg.cond(V))
            if not np.isfinite(cond_v) or cond_v > 1e12:
                recon = None
            else:
                recon = (V * w) @ np.linalg.inv(V)
                recon = recon.real if np.allclose(recon.imag, 0, atol=1e-10) else recon
            factors = {"eigenvalues": w, "eigenvectors": V}
        out = Out({"decomposition": d, "shape": list(A.shape), "factors": factors})
        if recon is None:
            out.outputs["reconstruction_error"] = None
            out.warnings.append("Eigenvector matrix is (nearly) singular: matrix is defective or ill-conditioned; "
                                "reconstruction V diag(w) V^-1 not computed.")
            out.check("diagonalizable", False, None, severity="warning")
            return out
        err = float(np.linalg.norm(A - recon))
        rel = _rel(err, A)
        out.outputs["reconstruction_error"] = {"frobenius": err, "relative": rel}
        out.check("reconstruction_accurate", rel < 1e-8, rel)
        out.uncertainty.append(UncertaintyEstimate(quantity="relative_reconstruction_error", estimate=rel, kind="tolerance",
                                                   source="numerical", method=d,
                                                   interpretation="||A - product(factors)||_F / ||A||_F in float64 arithmetic."))
        if d == "svd":
            out.visualizations.append(viz.bar("Singular values", list(range(1, len(factors["S"]) + 1)), factors["S"], "sigma"))
        return out

    @algorithm("matrix_properties", inputs=PropertiesInputs,
               capabilities=["linear_algebra", "determinant", "matrix_inverse", "matrix_rank", "condition_number", "matrix_norms"],
               backend="numpy.linalg", complexity="O(n^3)")
    def matrix_properties(self, p: PropertiesInputs, ctx) -> Out:
        """Determinant, inverse, rank, condition number, norms, trace and definiteness of a matrix."""
        A = _matrix(p.A)
        s = np.linalg.svd(A, compute_uv=False)
        tol = p.rank_tol if p.rank_tol is not None else max(A.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
        rank = int(np.sum(s > tol))
        cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
        res = {"shape": list(A.shape), "rank": rank, "rank_tolerance": tol, "singular_values": s,
               "condition_number_2": cond,
               "norms": {"frobenius": float(np.linalg.norm(A, "fro")), "spectral": float(s[0]),
                         "one": float(np.linalg.norm(A, 1)), "inf": float(np.linalg.norm(A, np.inf)),
                         "nuclear": float(s.sum())}}
        out = Out(res)
        if A.shape[0] == A.shape[1]:
            sign, logdet = np.linalg.slogdet(A)
            res["determinant"] = float(sign * np.exp(logdet)) if sign != 0 else 0.0
            res["log_abs_determinant"] = float(logdet)
            res["trace"] = float(np.trace(A))
            sym = bool(np.allclose(A, A.T, atol=1e-12 * max(1.0, np.abs(A).max())))
            res["symmetric"] = sym
            if sym:
                ev = np.linalg.eigvalsh(A)
                res["definiteness"] = ("positive_definite" if ev.min() > tol else "positive_semidefinite" if ev.min() >= -tol
                                       else "negative_definite" if ev.max() < -tol else "negative_semidefinite"
                                       if ev.max() <= tol else "indefinite")
            if rank == A.shape[0]:
                inv = np.linalg.inv(A)
                res["inverse"] = inv
                ierr = float(np.linalg.norm(A @ inv - np.eye(A.shape[0])))
                res["inverse_residual"] = ierr
                out.check("inverse_residual_small", ierr < 1e-8 * max(1.0, cond), ierr, severity="warning")
            else:
                res["inverse"] = None
                res["pseudo_inverse"] = np.linalg.pinv(A, rcond=tol / s[0] if s[0] > 0 else 1e-15)
                out.warnings.append("Matrix is singular to working precision; returned Moore-Penrose pseudo-inverse.")
        else:
            res["pseudo_inverse"] = np.linalg.pinv(A)
        if cond > 1e12:
            out.warnings.append(f"Ill-conditioned matrix (cond = {cond:.3g}); expect loss of ~{np.log10(cond):.0f} digits.")
        out.check("well_conditioned", cond < 1e12, cond, severity="warning")
        return out

    @algorithm("tensor_contraction", inputs=EinsumInputs, capabilities=["tensor_algebra", "tensor_contraction"],
               backend="numpy.einsum", complexity="product of all index dimensions (worst case)")
    def tensor_contraction(self, p: EinsumInputs, ctx) -> Out:
        """Einstein-summation tensor contraction with a strictly validated subscript string."""
        sub = p.subscripts.replace(" ", "")
        if not _EINSUM_RE.fullmatch(sub):
            raise InputValidationError("subscripts may contain only letters, commas and a single '->'")
        lhs = sub.split("->")[0].split(",")
        if len(lhs) != len(p.operands):
            raise InputValidationError(f"subscripts name {len(lhs)} operands, {len(p.operands)} given")
        ops = [as_array(o, f"operand[{i}]") for i, o in enumerate(p.operands)]
        dims: dict[str, int] = {}
        for i, (labels, op) in enumerate(zip(lhs, ops, strict=True)):
            if len(labels) != op.ndim:
                raise InputValidationError(f"operand {i} has {op.ndim} dims but subscript '{labels}' has {len(labels)}")
            for lab, n in zip(labels, op.shape, strict=True):
                if dims.setdefault(lab, n) != n:
                    raise InputValidationError(f"index '{lab}' has inconsistent sizes {dims[lab]} and {n}")
        if "->" in sub and any(c not in dims for c in sub.split("->")[1]):
            raise InputValidationError("output subscript uses an index absent from the inputs")
        work = float(np.prod([float(v) for v in dims.values()]))
        if work > 5e8:
            raise InputValidationError(f"contraction too large (index space {work:.3g} > 5e8)")
        result = np.einsum(sub, *ops, optimize=p.optimize)
        path = np.einsum_path(sub, *ops, optimize="greedy")[1] if p.optimize and len(ops) > 2 else None
        out = Out({"result": result, "shape": list(np.shape(result)), "index_dimensions": dims, "contraction_path": path})
        out.check("finite_result", bool(np.all(np.isfinite(result))), None)
        return out

    @algorithm("nmf", inputs=NMFInputs, capabilities=["matrix_factorization", "non_negative_matrix_factorization"],
               backend="numpy (Lee-Seung multiplicative updates) | sklearn.decomposition.NMF", deterministic=False,
               complexity="O(iter * m n r)", assumptions=["V is element-wise non-negative", "Solution is a local optimum"])
    def nmf(self, p: NMFInputs, ctx) -> Out:
        """Non-negative matrix factorization V ~ W H with reconstruction error."""
        V = _matrix(p.V, "V")
        if V.min() < 0:
            raise InputValidationError("NMF requires a non-negative matrix")
        if p.rank > min(V.shape):
            raise InputValidationError("rank must be <= min(m, n)")
        if p.solver == "sklearn":
            try:
                from sklearn.decomposition import NMF
            except ImportError:
                raise BackendUnavailableError("solver='sklearn' requires scikit-learn") from None
            seed = int(ctx.rng().integers(0, 2**31 - 1))
            model = NMF(n_components=p.rank, init="nndsvda", max_iter=p.max_iter, tol=p.tol, random_state=seed)
            W = model.fit_transform(V)
            H = model.components_
            n_iter, conv = int(model.n_iter_), int(model.n_iter_) < p.max_iter
        else:
            W, H, n_iter, conv = _nmf_multiplicative(V, p.rank, p.max_iter, p.tol, ctx.rng())
        err = float(np.linalg.norm(V - W @ H))
        out = Out({"W": W, "H": H, "rank": p.rank, "iterations": n_iter, "converged": conv,
                   "reconstruction_error": {"frobenius": err, "relative": _rel(err, V)}, "solver": p.solver})
        out.check("converged", conv, n_iter, severity="warning")
        out.check("non_negative_factors", bool(W.min() >= 0 and H.min() >= 0), None)
        out.warnings.append("NMF is non-convex: factors depend on initialization (seed) and are unique only up to scaling/permutation.")
        out.visualizations.append(viz.heatmap("NMF components H", H.tolist(), colorscale="Viridis"))
        return out

    # ------------------------------------------------------------- polynomials
    @algorithm("polynomial", inputs=PolyInputs, capabilities=["polynomial_algebra", "polynomial_roots"],
               backend="numpy.polynomial.Polynomial", complexity="O(d^3) for roots (companion matrix eigenvalues)")
    def polynomial(self, p: PolyInputs, ctx) -> Out:
        """Roots, derivative, integral, product, sum, quotient or evaluation of polynomials (ascending coefficients)."""
        P = Polynomial(as_array(p.coefficients, "coefficients", 1)).trim()
        out = Out({"operation": p.operation, "degree": int(P.degree()), "coefficient_order": "ascending"})
        o = p.operation
        if o in ("multiply", "add", "divide"):
            if p.other is None:
                raise InputValidationError(f"operation '{o}' needs 'other'")
            Q = Polynomial(as_array(p.other, "other", 1)).trim()
            if o == "multiply":
                out.outputs["coefficients"] = (P * Q).coef
            elif o == "add":
                out.outputs["coefficients"] = (P + Q).coef
            else:
                if np.all(Q.coef == 0):
                    raise InputValidationError("division by the zero polynomial")
                quo, rem = divmod(P, Q)
                out.outputs.update({"quotient": quo.coef, "remainder": rem.coef})
        elif o == "derivative":
            out.outputs["coefficients"] = P.deriv(p.order).coef
        elif o == "integral":
            out.outputs["coefficients"] = P.integ(p.order).coef
            out.outputs["integration_constant"] = 0.0
        elif o == "evaluate":
            if p.x is None:
                raise InputValidationError("operation 'evaluate' needs 'x'")
            x = as_array(p.x, "x", 1)
            out.outputs.update({"x": x, "values": P(x)})
        else:
            if P.degree() < 1:
                raise InputValidationError("roots need a polynomial of degree >= 1")
            r = P.roots()
            resid = np.abs(P(r))
            out.outputs.update({"roots": r, "residuals": resid, "real_roots": np.sort(r[np.abs(np.imag(r)) < 1e-10].real)})
            scale = np.abs(P.coef).max()
            out.check("roots_satisfy_polynomial", bool(np.all(resid <= 1e-6 * scale * np.maximum(1, np.abs(r)) ** P.degree())),
                      resid.max(), severity="warning")
            out.warnings.append("Roots come from companion-matrix eigenvalues; repeated roots are ill-conditioned.")
        return out

    # -------------------------------------------------------------- symbolic AD
    @algorithm("symbolic_derivatives", inputs=SymbolicDiffInputs,
               capabilities=["gradient", "jacobian", "hessian", "automatic_differentiation"],
               backend="sympy exact differentiation + numeric evaluation",
               assumptions=["Functions are differentiable at the evaluation point"])
    def symbolic_derivatives(self, p: SymbolicDiffInputs, ctx) -> Out:
        """Exact gradient, Jacobian and Hessian (symbolic AD) evaluated at a point."""
        missing = [v for v in p.variables if v not in p.at]
        if missing:
            raise InputValidationError(f"'at' lacks values for {missing}")
        syms = [sp.Symbol(v, real=True) for v in p.variables]
        point = [p.at[v] for v in p.variables]
        exprs = [parse_expression(e, p.variables) for e in p.expressions]
        J = sp.Matrix([[sp.diff(e, s) for s in syms] for e in exprs])
        Jf = compile_numeric(J, p.variables)
        Jv = np.array(Jf(*point), dtype=float).reshape(len(exprs), len(syms))
        vals = [float(compile_numeric(e, p.variables)(*point)) for e in exprs]
        res = {"variables": p.variables, "point": p.at, "values": vals,
               "jacobian": Jv, "jacobian_symbolic": [[str(c) for c in J.row(i)] for i in range(J.rows)]}
        if len(exprs) == 1:
            res["gradient"] = Jv[0]
            res["gradient_symbolic"] = [str(c) for c in J.row(0)]
            if p.hessian:
                H = sp.hessian(exprs[0], syms)
                Hv = np.array(compile_numeric(H, p.variables)(*point), dtype=float).reshape(len(syms), len(syms))
                res["hessian"] = Hv
                res["hessian_symbolic"] = [[str(c) for c in H.row(i)] for i in range(H.rows)]
                ev = np.linalg.eigvalsh((Hv + Hv.T) / 2)
                res["hessian_eigenvalues"] = ev
                res["stationary_point_type"] = (None if np.linalg.norm(Jv) > 1e-8 else
                                                "minimum" if ev.min() > 0 else "maximum" if ev.max() < 0 else
                                                "saddle" if ev.min() < 0 < ev.max() else "degenerate")
        out = Out(res)
        out.check("finite_derivatives", bool(np.all(np.isfinite(Jv))), None)
        out.visualizations.append(viz.latex("Jacobian", [sp.latex(J)]))
        return out

    @algorithm("arbitrary_precision", inputs=PrecisionInputs, capabilities=["arbitrary_precision_arithmetic"],
               backend="sympy.evalf / mpmath", complexity="roughly O(M(d) log d) per elementary function for d digits")
    def arbitrary_precision(self, p: PrecisionInputs, ctx) -> Out:
        """Evaluate an expression to a requested number of significant digits with an error estimate."""
        subs_names = list(p.substitutions)
        expr = parse_expression(p.expression)
        subs = {sp.Symbol(k, real=True): parse_expression(v, allowed_symbols=[]) for k, v in p.substitutions.items()}
        e = expr.subs(subs)
        unbound = sorted(str(s) for s in e.free_symbols)
        if unbound:
            raise InputValidationError(f"unbound symbols {unbound}; give values in 'substitutions' (have {subs_names})")
        val = e.evalf(p.digits, maxn=max(100, 4 * p.digits))
        ref = e.evalf(p.digits + 20, maxn=max(120, 4 * p.digits + 80))
        diff = sp.N(sp.Abs(ref - val), 5) if val.is_number else None
        out = Out({"value": str(val), "digits": p.digits, "expression": str(e),
                   "float64": float(sp.re(val)) if val.is_number and abs(sp.re(val)) < 1e308 else None,
                   "is_real": bool(sp.im(val) == 0) if val.is_number else None,
                   "difference_from_higher_precision": str(diff) if diff is not None else None})
        out.uncertainty.append(UncertaintyEstimate(quantity="value", estimate=None, kind="tolerance", source="numerical",
                                                   method=f"evalf at {p.digits} digits vs {p.digits + 20} digits",
                                                   interpretation=f"Agreement with a {p.digits + 20}-digit evaluation; "
                                                   "difference reported in 'difference_from_higher_precision'."))
        return out

    # ------------------------------------------------------------------ sparse
    @algorithm("sparse_matrix", deterministic=False, inputs=SparseInputs, capabilities=["sparse_matrices", "sparse_eigenvalues"],
               backend="scipy.sparse / ARPACK", complexity="O(nnz) per matvec; ARPACK O(k nnz iterations)")
    def sparse_matrix(self, p: SparseInputs, ctx) -> Out:
        """Statistics, mat-vec products, norms and a few extreme eigen/singular values of a sparse matrix."""
        A = _coo(p.coo)
        m, n = A.shape
        res = {"shape": [m, n], "nnz": int(A.nnz), "density": A.nnz / (m * n), "operation": p.operation}
        out = Out(res)
        if p.operation == "stats":
            coo = A.tocoo()
            rn = np.diff(A.indptr)
            res.update({"row_nnz": {"min": int(rn.min()), "max": int(rn.max()), "mean": float(rn.mean())},
                        "empty_rows": int(np.sum(rn == 0)),
                        "bandwidth": int(np.max(np.abs(coo.row - coo.col))) if A.nnz else 0,
                        "symmetric": bool(m == n and abs(A - A.T).max() <= 1e-12 * max(1.0, abs(A).max())) if A.nnz else m == n,
                        "diagonally_dominant": bool(m == n and np.all(2 * np.abs(A.diagonal()) >= np.asarray(abs(A).sum(axis=1)).ravel()))})
            if A.nnz:
                sub = A[: min(m, 200), : min(n, 200)].toarray()
                out.visualizations.append(viz.heatmap("Sparsity pattern (top-left block)", (sub != 0).astype(int).tolist(),
                                                      colorscale="Greys"))
        elif p.operation == "matvec":
            if p.vector is None or len(p.vector) != n:
                raise InputValidationError(f"'vector' of length {n} required")
            res["result"] = A @ as_array(p.vector, "vector", 1)
        elif p.operation == "norm":
            res["norms"] = {"frobenius": float(spla.norm(A, "fro")), "one": float(spla.norm(A, 1)),
                            "inf": float(spla.norm(A, np.inf))}
        elif p.operation == "eigs":
            if m != n:
                raise InputValidationError("eigs requires a square matrix")
            sym = abs(A - A.T).max() <= 1e-12 * max(1.0, abs(A).max()) if A.nnz else True
            if p.k >= n - 1:
                w = np.linalg.eigvalsh(A.toarray()) if sym else np.linalg.eigvals(A.toarray())
                res["note"] = "k >= n-1: computed all eigenvalues densely"
            elif sym:
                which = p.which
                w = spla.eigsh(A.astype(float), k=p.k, which=which,
                               return_eigenvectors=False)
            else:
                which = {"LA": "LR", "SA": "SR"}.get(p.which, p.which)
                w = spla.eigs(A.astype(float), k=p.k, which=which, return_eigenvectors=False)
            res.update({"eigenvalues": np.sort_complex(w) if np.iscomplexobj(w) else np.sort(w), "symmetric": bool(sym)})
        else:
            if p.k >= min(m, n):
                s = np.linalg.svd(A.toarray(), compute_uv=False)
            else:
                s = spla.svds(A.astype(float), k=p.k, return_singular_vectors=False, random_state=int(ctx.rng().integers(2**31)))
            res["singular_values"] = np.sort(s)[::-1]
        return out
