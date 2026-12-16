import numpy as np

SPD = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]


def test_decompositions_reconstruct_reference_matrix(run):
    for d in ["svd", "qr", "lu", "cholesky", "eigh", "eig", "schur"]:
        r = run("mathematical", "matrix_decomposition", A=SPD, decomposition=d)
        assert r.outputs["reconstruction_error"]["relative"] < 1e-10, d
        assert r.validation.state.value == "passed"
    w = run("mathematical", "matrix_decomposition", A=SPD, decomposition="eigh").outputs["factors"]["eigenvalues"]
    assert np.allclose(w, np.linalg.eigvalsh(SPD))


def test_matrix_properties(run):
    o = run("mathematical", "matrix_properties", A=SPD).outputs
    assert abs(o["determinant"] - np.linalg.det(SPD)) < 1e-12
    assert np.allclose(np.array(o["inverse"]) @ np.array(SPD), np.eye(3), atol=1e-12)
    assert o["rank"] == 3 and o["definiteness"] == "positive_definite"
    sing = run("mathematical", "matrix_properties", A=[[1, 2], [2, 4]]).outputs
    assert sing["rank"] == 1 and sing["inverse"] is None and sing["pseudo_inverse"] is not None


def test_einsum_and_validation(run):
    a = np.arange(6.0).reshape(2, 3)
    b = np.arange(12.0).reshape(3, 4)
    r = run("mathematical", "tensor_contraction", subscripts="ij,jk->ik", operands=[a.tolist(), b.tolist()])
    assert np.allclose(r.outputs["result"], a @ b)
    bad = run("mathematical", "tensor_contraction", expect_success=False, subscripts="ij,jk->ik;import os",
              operands=[a.tolist(), b.tolist()])
    assert bad.status.value == "failed"
    mismatch = run("mathematical", "tensor_contraction", expect_success=False, subscripts="ij,jk->ik",
                   operands=[a.tolist(), a.tolist()])
    assert "inconsistent" in mismatch.errors[0]


def test_nmf_and_polynomial(run):
    rng = np.random.default_rng(1)
    V = rng.random((20, 2)) @ rng.random((2, 15))
    r = run("mathematical", "nmf", V=V.tolist(), rank=2, max_iter=3000, tol=1e-10)
    assert r.outputs["reconstruction_error"]["relative"] < 1e-2
    roots = run("mathematical", "polynomial", coefficients=[-6, 11, -6, 1]).outputs["real_roots"]
    assert np.allclose(roots, [1, 2, 3])
    prod = run("mathematical", "polynomial", coefficients=[1, 1], operation="multiply", other=[-1, 1]).outputs
    assert np.allclose(prod["coefficients"], [-1, 0, 1])


def test_symbolic_derivatives_hessian_of_quadratic(run):
    # f = x^T A x / 2 with A = [[2,1],[1,3]] -> Hessian = A, gradient = A x
    r = run("mathematical", "symbolic_derivatives", expressions=["x^2 + x*y + 1.5*y^2"], variables=["x", "y"],
            at={"x": 1.0, "y": 2.0})
    o = r.outputs
    assert np.allclose(o["hessian"], [[2, 1], [1, 3]])
    assert np.allclose(o["gradient"], [4, 7])
    j = run("mathematical", "symbolic_derivatives", expressions=["x*y", "sin(x)"], variables=["x", "y"],
            at={"x": 0.0, "y": 3.0}).outputs
    assert np.allclose(j["jacobian"], [[3, 0], [1, 0]])


def test_arbitrary_precision_pi_and_unsafe(run):
    o = run("mathematical", "arbitrary_precision", expression="pi", digits=100).outputs
    assert o["value"].startswith("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")
    o2 = run("mathematical", "arbitrary_precision", expression="sqrt(x)", substitutions={"x": "2"}, digits=30).outputs
    assert o2["value"].startswith("1.41421356237309504880168872")
    bad = run("mathematical", "arbitrary_precision", expect_success=False, expression="__import__('os')")
    assert bad.status.value == "failed"
    too_many = run("mathematical", "arbitrary_precision", expect_success=False, expression="pi", digits=5000)
    assert too_many.status.value == "failed"


def test_sparse(run):
    n = 50
    rows = list(range(n)) + list(range(n - 1)) + list(range(1, n))
    cols = list(range(n)) + list(range(1, n)) + list(range(n - 1))
    data = [2.0] * n + [-1.0] * (2 * (n - 1))
    coo = {"row": rows, "col": cols, "data": data, "shape": [n, n]}
    s = run("mathematical", "sparse_matrix", coo=coo).outputs
    assert s["nnz"] == 3 * n - 2 and s["symmetric"] and s["bandwidth"] == 1
    e = run("mathematical", "sparse_matrix", coo=coo, operation="eigs", k=2, which="LA").outputs
    exact = 2 - 2 * np.cos(np.arange(1, n + 1) * np.pi / (n + 1))
    assert np.allclose(sorted(e["eigenvalues"]), sorted(exact)[-2:], atol=1e-8)
