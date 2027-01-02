"""`ucip run` answers command-line mistakes with one line on stderr and exit status 2, never a traceback."""

from __future__ import annotations

import json

import pytest
from ucip.cli import main


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("UCIP_HOME", str(tmp_path))


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["run", "numerical", "quad", "{bad json"], "inputs are not valid JSON (Expecting property name"),
        (["run", "numerical", "quad", "[1, 2]"], "inputs must be a JSON object, not list"),
        (["run", "nope", "quad", "{}"], "unknown engine 'nope'; `ucip engines` lists them"),
        (["run", "numerical", "nope", "{}"], "has no algorithm 'nope'. Available:"),
    ],
)
def test_mistakes_get_one_line(argv, expected, capsys):
    assert main(argv) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert expected in out.err and "Traceback" not in out.err
    assert out.err.startswith("ucip run: ") and out.err.count("\n") == 1


def test_run_still_prints_the_result(capsys):
    assert main(["run", "numerical", "quad", '{"expression": "x", "lower": 0, "upper": 1}']) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["status"] == "succeeded" and abs(res["outputs"]["value"] - 0.5) < 1e-12


def test_invalid_input_is_a_failed_result_not_a_usage_error(capsys):
    # the inputs parse, the engine rejects them: that is a result (exit 1), with the readable message
    assert main(["run", "numerical", "quad", '{"expression": "x"}']) == 1
    res = json.loads(capsys.readouterr().out)
    assert res["status"] == "failed"
    assert any("2 problems: lower: Field required; upper: Field required" in e for e in res["errors"])
