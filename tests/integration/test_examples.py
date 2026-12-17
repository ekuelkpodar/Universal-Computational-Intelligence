"""Run every example script (opt-in: UCIP_RUN_EXAMPLES=1; CI runs it). Each example asserts its scientific claims."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parents[2] / "examples"
SCRIPTS = sorted(EX.glob("[0-9][0-9]_*.py"))


def test_twenty_examples_exist():
    assert len(SCRIPTS) == 20
    assert len(list((EX.parent / "notebooks").glob("*.ipynb"))) == 20


@pytest.mark.skipif(os.environ.get("UCIP_RUN_EXAMPLES") != "1", reason="set UCIP_RUN_EXAMPLES=1 to run examples")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example_runs(script, tmp_path):
    env = {**os.environ, "UCIP_HOME": str(tmp_path)}
    env.pop("UCIP_URL", None)
    proc = subprocess.run([sys.executable, script.name], cwd=EX, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
