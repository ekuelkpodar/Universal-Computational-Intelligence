import sympy as sp

x = sp.Symbol("x", real=True)


def test_differentiation_and_simplification_benchmark(run):
    d = run("symbolic_computing", "differentiate", expression="sin(x^2)", variables=["x"]).outputs
    assert d["result"] == "2*x*cos(x**2)" and "\\cos" in d["latex"]
    mixed = run("symbolic_computing", "differentiate", expression="x^3*y^2", variables=[["x", 2], ["y", 1]]).outputs
    assert mixed["result"] == "12*x*y"
    s = run("symbolic_computing", "transform", expression="sin(x)^2 + cos(x)^2").outputs
    assert s["result"] == "1"
    f = run("symbolic_computing", "transform", expression="x^2 - 5*x + 6", operation="factor")
    assert f.outputs["result"] == "(x - 3)*(x - 2)" and f.validation.state.value == "passed"
    e = run("symbolic_computing", "transform", expression="(x + 1)^3", operation="expand").outputs
    assert e["result"] == "x**3 + 3*x**2 + 3*x + 1"


def test_integration(run):
    g = run("symbolic_computing", "integrate", expression="exp(-x^2)", lower="-oo", upper="oo").outputs
    assert g["result"] == "sqrt(pi)" and abs(g["numeric"] - 1.7724538509055159) < 1e-12
    i = run("symbolic_computing", "integrate", expression="x*exp(x)").outputs
    assert sp.simplify(sp.sympify(i["result"], locals={"x": x}) - (x - 1) * sp.exp(x)) == 0


def test_solve_equations_and_systems(run):
    s = run("symbolic_computing", "solve", equations=["x^2 - 5*x + 6 = 0"], variables=["x"]).outputs
    assert sorted(s["solutions"]) == ["2", "3"]
    c = run("symbolic_computing", "solve", equations=["x^2 + 1 = 0"], variables=["x"]).outputs
    assert set(c["solutions"]) == {"I", "-I"}
    r = run("symbolic_computing", "solve", equations=["x^2 + 1 = 0"], variables=["x"], domain="real").outputs
    assert r["solution_set"] == "EmptySet"
    sys_ = run("symbolic_computing", "solve", equations=["x + y = 3", "x - y = 1"], variables=["x", "y"]).outputs
    assert sys_["solutions"] == [{"x": "2", "y": "1"}]


def test_polynomial_series_limit_matrix_subs(run):
    p = run("symbolic_computing", "polynomial", expression="x^3 - 6*x^2 + 11*x - 6", variables=["x"], other="x^2 - 1").outputs
    assert p["roots"] == {"1": 1, "2": 1, "3": 1} and p["gcd"] == "x - 1" and p["total_degree"] == 3
    se = run("symbolic_computing", "series", expression="exp(x)", order=4).outputs
    assert se["polynomial_part"] == "x**3/6 + x**2/2 + x + 1"
    lim = run("symbolic_computing", "limit", expression="sin(x)/x").outputs
    assert lim["result"] == "1"
    m = run("symbolic_computing", "matrix", matrix=[["a", "b"], ["c", "d"]], operations=["det", "inverse", "eigenvals", "rank"]).outputs
    assert m["det"]["result"] == "a*d - b*c" and m["rank"] == 2
    sub = run("symbolic_computing", "substitute", expression="x^2 + y", substitutions={"x": "sqrt(2)", "y": "1"}).outputs
    assert sub["result"] == "3" and sub["numeric"] == 3.0


def test_dimensional_analysis(run):
    dims = {"En": {"M": 1, "L": 2, "T": -2}, "m": {"M": 1}, "c": {"L": 1, "T": -1}, "v": {"L": 1, "T": -1},
            "h": {"L": 1}, "g": {"L": 1, "T": -2}}
    ok = run("symbolic_computing", "dimensional_analysis", expression="En = m*c^2 + m*g*h", dimensions=dims).outputs
    assert ok["consistent"] and ok["dimension_string"] == "L^2 M T^-2"
    bad = run("symbolic_computing", "dimensional_analysis", expression="En = m*c + m*v^2/2", dimensions=dims).outputs
    assert not bad["consistent"] and len(bad["issues"]) >= 1
    trans = run("symbolic_computing", "dimensional_analysis", expression="exp(m)", dimensions=dims).outputs
    assert not trans["consistent"]


def test_unsafe_and_invalid(run):
    bad = run("symbolic_computing", "transform", expect_success=False, expression="__import__('os').system('ls')")
    assert bad.status.value == "failed" and "not allowed" in bad.errors[0]
    big = run("symbolic_computing", "matrix", expect_success=False, matrix=[["1"] * 7] * 7)
    assert big.status.value == "failed"
    unk = run("symbolic_computing", "dimensional_analysis", expect_success=False, expression="a + b", dimensions={"a": {"L": 1}})
    assert "no dimensions declared" in unk.errors[0]


def test_budget_reports_not_found(run):
    r = run("symbolic_computing", "integrate", expression="exp(sin(x)^3)*log(x)^5/(1 + x^7)", timeout_s=0.2).outputs
    assert r["found"] is False
