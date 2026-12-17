"""Run engine benchmark suites and write a Markdown report.

Each engine has a ``tests/engines/test_<engine>.py`` module that checks results against known
analytic or reference solutions (the engine's declared ``benchmark``). This script runs them with
pytest, records per-engine pass/fail and wall time, and writes a report that contains only what was
measured on this machine. It never contains hard-coded or remembered numbers.

Usage: ``python benchmarks/run_benchmarks.py [--output benchmark-report.md] [--engines a,b]``
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET  # parses pytest's own report only
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_engine(engine_id: str) -> dict:
    test = ROOT / "tests" / "engines" / f"test_{engine_id}.py"
    if not test.exists():
        return {"engine": engine_id, "status": "no benchmark tests", "seconds": 0.0, "passed": 0, "failed": 0}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        # counts come from the JUnit XML report, not from console text (addopts may silence the summary line)
        proc = subprocess.run([sys.executable, "-m", "pytest", str(test), "-p", "no:cacheprovider", f"--junitxml={report}"],
                              cwd=ROOT, capture_output=True, text=True, timeout=1800)
        dt = time.perf_counter() - t0
        passed = failed = skipped = 0
        if report.exists():
            suite = ET.parse(report).getroot()
            suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
            total, fails, errs, skipped = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
            failed = fails + errs
            passed = total - failed - skipped
    tail = f"{passed} passed, {failed} failed, {skipped} skipped"
    return {"engine": engine_id, "status": "pass" if proc.returncode == 0 else "FAIL", "seconds": round(dt, 2),
            "passed": passed, "failed": failed, "skipped": skipped, "summary": tail}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="benchmark-report.md")
    ap.add_argument("--engines", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "packages" / "ucip" / "src"))
    from ucip.core.registry import get_registry

    reg = get_registry()
    ids = [e for e in args.engines.split(",") if e] or reg.ids()
    rows = []
    for eid in ids:
        r = run_engine(eid)
        eng = reg.get(eid)
        r.update(number=eng.number, name=eng.name, benchmark=eng.benchmark or "", status_declared=eng.status.value)
        rows.append(r)
        print(f"{eid:28s} {r['status']:18s} {r['seconds']:7.1f}s {r.get('summary', '')}", flush=True)
    rows.sort(key=lambda r: r["number"])
    lines = ["# UCIP benchmark report", "",
             f"Generated {datetime.now(UTC).isoformat(timespec='seconds')} on {platform.platform()} / Python {platform.python_version()}.",
             "Each row is a pytest run of the engine's reference-solution tests on this machine; nothing is copied from elsewhere.", "",
             "| # | engine | declared status | result | tests passed | failed | time (s) | benchmark |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['number']} | {r['engine']} | {r['status_declared']} | {r['status']} | {r['passed']} | {r['failed']} | "
                     f"{r['seconds']} | {r['benchmark'].replace('|', '/')} |")
    missing = set(range(1, 41)) - {r["number"] for r in rows}
    if missing:
        lines += ["", f"Engines not registered in this installation: {sorted(missing)}"]
    Path(args.output).write_text("\n".join(lines) + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    return 0 if all(r["status"] in ("pass", "no benchmark tests") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
