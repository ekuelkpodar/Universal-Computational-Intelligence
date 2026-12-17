# Engine 01 — Mathematical Engine (`mathematical`)

## Problem solved
Core mathematical operations that other engines and users need routinely: dense linear algebra with
verified decompositions, tensor contraction, non-negative matrix factorization, polynomial algebra,
exact derivatives (gradient / Jacobian / Hessian) of user expressions, arbitrary-precision evaluation
and analysis of sparse matrices.

## Scientific & mathematical foundations
- **Matrix decompositions**: SVD `A = U Σ Vᵀ`, QR `A = QR`, LU with partial pivoting `A = PLU`,
  Cholesky `A = LLᵀ` (SPD), symmetric eigendecomposition `A = V Λ Vᵀ`, general eigendecomposition
  `A = V Λ V⁻¹` (diagonalizable matrices) and real Schur `A = Z T Zᵀ`. Each result reports the
  reconstruction error `‖A − product(factors)‖_F / ‖A‖_F`.
- **Matrix properties**: rank from the SVD with tolerance `max(m,n)·ε·σ_max`, 2-norm condition number
  `σ_max/σ_min`, Frobenius/spectral/1/∞/nuclear norms, determinant via `slogdet`, definiteness from
  eigenvalues of symmetric matrices, inverse with residual `‖A A⁻¹ − I‖`, Moore–Penrose pseudo-inverse.
- **Einstein summation** with strict validation of the subscript grammar (`[a-zA-Z,]` and one `->`).
- **NMF** `V ≈ WH`, `W,H ≥ 0`, Lee–Seung multiplicative updates minimizing the Frobenius loss (non-convex).
- **Polynomials** in the power basis via `numpy.polynomial.Polynomial` (ascending coefficients);
  roots are companion-matrix eigenvalues.
- **Symbolic AD**: expressions are safely parsed into SymPy, differentiated exactly and evaluated
  numerically; the Hessian spectrum classifies stationary points.
- **Arbitrary precision**: SymPy `evalf` (mpmath backend) at `d` digits, cross-checked at `d+20` digits.
- **Sparse matrices**: CSR statistics, ARPACK (`eigsh`/`eigs`/`svds`) for a few extreme eigen/singular values.

## Algorithms
| id | backend | status |
|---|---|---|
| `matrix_decomposition` | numpy.linalg / scipy.linalg | implemented |
| `matrix_properties` | numpy.linalg | implemented |
| `tensor_contraction` | numpy.einsum | implemented |
| `nmf` | numpy multiplicative updates, optional `solver="sklearn"` | implemented |
| `polynomial` | numpy.polynomial | implemented |
| `symbolic_derivatives` | sympy diff + lambdify | implemented |
| `arbitrary_precision` | sympy evalf / mpmath | implemented |
| `sparse_matrix` | scipy.sparse / ARPACK | implemented |

## Package integrations
numpy, scipy (linalg, sparse, ARPACK), sympy, mpmath; scikit-learn optional for NMF (`solver="sklearn"`,
reports `BackendUnavailableError` if missing). JAX, tensorly and opt_einsum are planned.

## Inputs
Matrices are lists of rows (`A`, `V`); sparse matrices use COO dicts
`{"row": [...], "col": [...], "data": [...], "shape": [m, n]}`; tensors are nested lists; expressions are
strings in the safe expression language (`^` allowed for powers). Limits: dense dimension ≤ 2000,
einsum index space ≤ 5·10⁸, digits ≤ 1000, polynomial degree ≤ 199.

## Output interpretation
Decompositions return the factors plus `reconstruction_error.relative`; a value near machine precision
(≈1e-15) confirms the factorization. `matrix_properties.condition_number_2` estimates digits lost in
solving `Ax=b` (`log10(cond)`). `arbitrary_precision.value` is a decimal string with the requested
significant digits; `difference_from_higher_precision` bounds the error.

## Assumptions
Real-valued input; `cholesky`/`eigh` require symmetry (and positive definiteness for Cholesky);
`eig` reconstruction needs a diagonalizable matrix (otherwise reported as not computed).

## Computational complexity
Dense factorizations O(n³); einsum proportional to the index space; NMF O(iter·m·n·r); ARPACK
O(k·nnz) per restart; arbitrary precision roughly O(M(d) log d) per elementary function.

## Known limitations
No complex-valued input matrices; no CP/Tucker tensor decompositions; AD is symbolic (not tape-based);
NMF finds a local optimum dependent on the seed.

## Example use cases
- Check numerical rank and conditioning of a design matrix before regression.
- Compute a Hessian at a candidate optimum and classify it (minimum/maximum/saddle).
- Evaluate constants or special expressions to 200 digits for reference values.

```json
{"engine_id": "mathematical", "algorithm_id": "matrix_decomposition",
 "inputs": {"A": [[4, 1, 0.5], [1, 3, 0.2], [0.5, 0.2, 2]]}, "parameters": {"decomposition": "cholesky"}}
```

## Validation benchmark
SVD, QR, LU, Cholesky, eigh, eig and Schur of a reference SPD matrix reconstruct it to < 1e-10 relative
error; the Hessian of `x² + xy + 1.5y²` equals `[[2,1],[1,3]]`; π to 100 digits matches the known
expansion; ARPACK eigenvalues of the 1-D Laplacian match `2 − 2cos(kπ/(n+1))`
(`tests/engines/test_mathematical.py`).

## Implementation status
Implemented: everything listed above. Planned: JAX AD backend, tensor decompositions, complex-valued
matrices, GPU linear algebra.
