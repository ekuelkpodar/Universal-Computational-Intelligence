"""CI check for the scientific coverage registry (M8).

Usage:
  UCIP_COVERAGE_TRACE=coverage-trace.json pytest ...        # run the suite and write the trace
  python scripts/check_coverage.py --trace coverage-trace.json [--write]

It fails (exit 1) on any of these:
- an engine with no row in the acceptance matrix, or a row that names no engine in the catalog;
- a required test that did not run or did not pass;
- a row without a passing reference or metamorphic test, or without a passing edge acceptance test;
- an algorithm that had executed tests in the previous registry but none in this trace.

With --write it also updates docs/validation/coverage/{registry.json,REPORT.md}.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "validation" / "coverage"


def _current_revision() -> str | None:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return rev + ("+uncommitted" if dirty else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--previous", default=str(OUT / "registry.json"))
    ap.add_argument("--revision", help="revision the trace was recorded at (default: HEAD, +uncommitted if the tree "
                                       "is dirty now). scripts/verify_release.py passes the state from before its run, "
                                       "since by the time this step runs the run has rewritten its own outputs")
    a = ap.parse_args(argv)
    from ucip.core.registry import get_registry
    from ucip.coverage.registry import build, load_matrix, problems, report_md

    trace = json.loads(Path(a.trace).read_text())
    rev = a.revision
    if rev is None:
        rev = _current_revision()
    prev_path = Path(a.previous)
    previous = json.loads(prev_path.read_text()) if prev_path.exists() else None
    reg = build(trace, catalog=get_registry().describe_all(), matrix=load_matrix(), revision=rev, previous=previous)
    probs = problems(reg, previous)
    if a.write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "registry.json").write_text(json.dumps(reg, indent=1) + "\n")
        (OUT / "REPORT.md").write_text(report_md(reg, probs))
    for p in probs:
        print("COVERAGE:", p)
    print(f"{reg['n_algorithms']} algorithms, {sum(bool(x['tests']) for x in reg['algorithms'])} executed by tests; "
          f"{len(probs)} problems")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
