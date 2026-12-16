"""Run engine benchmark suites and write a Markdown report.

Each engine has a ``tests/engines/test_<engine>.py`` module that checks results against known
analytic or reference solutions (the engine's declared ``benchmark``). This script runs them with
pytest, records per-engine pass/fail and wall time, and writes a report that contains only what was
measured on this machine. It never contains hard-coded or remembered numbers.

Usage: ``python benchmarks/run_benchmarks.py [--output benchmark-report.md] [--engines a,b]``
"""

from __future__ import annotations

import argparse
import re
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_engine(engine_id: str) -> dict:
    test = ROOT / "tests" / "engines" / f"test_{engine_id}.py"
    if not test.exists():
        return {"engine": engine_id, "status": "no benchmark tests", "seconds": 0.0, "passed": 0, "failed": 0}
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "pytest", str(test), "-q", "-p", "no:cacheprovider", "--no-header", "-rN"],
                          cwd=ROOT, capture_output=True, text=True, timeout=1800)
    dt = time.perf_counter() - t0
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    passed = failed = skipped = 0

    for n, kind in re.findall(r"(\d+) (passed|failed|skipped|error|errors)", tail):
        if kind == "passed":
            passed = int(n)
        elif kind in ("failed", "error", "errors"):
            failed += int(n)
        elif kind == "skipped":
            skipped = int(n)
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
