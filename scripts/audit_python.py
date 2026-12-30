"""Fail on any known vulnerability in the installed third-party Python packages, except a documented exception.

An exception in security/audit_exceptions.json is honoured only while (1) no fixed version is published,
(2) its review date has not passed and (3) no UCIP source file references the affected API. Usage:

    python scripts/audit_python.py [--requirements audit-requirements.txt]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess  # nosec B404
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["packages", "scripts", "benchmarks", "examples", "experiments", "apps/api"]


def api_references(names: list[str]) -> list[str]:
    hits = []
    pat = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b")
    for top in SOURCES:
        for f in (ROOT / top).rglob("*.py") if (ROOT / top).exists() else []:
            if f.resolve() == Path(__file__).resolve():
                continue
            if pat.search(f.read_text(errors="ignore")):
                hits.append(str(f.relative_to(ROOT)))
    return hits


def evaluate(report: dict, exceptions: list[dict], today: dt.date) -> list[str]:
    problems = []
    by_id = {e["id"]: e for e in exceptions}
    for dep in report.get("dependencies", []):
        for v in dep.get("vulns", []):
            ids = {v["id"], *v.get("aliases", [])}
            exc = next((by_id[i] for i in ids if i in by_id), None)
            where = f"{dep['name']} {dep['version']} {v['id']}"
            if exc is None:
                problems.append(f"{where}: not accepted (fix versions: {v.get('fix_versions') or 'none'})")
                continue
            if exc["package"].lower() != dep["name"].lower() or dep["version"] not in exc["versions"]:
                problems.append(f"{where}: exception {exc['id']} does not cover this package version")
            if v.get("fix_versions"):
                problems.append(f"{where}: a fix is published ({', '.join(v['fix_versions'])}); upgrade instead")
            if dt.date.fromisoformat(exc["review_by"]) < today:
                problems.append(f"{where}: exception review date {exc['review_by']} has passed")
            refs = api_references(exc.get("affected_api", []))
            if refs:
                problems.append(f"{where}: UCIP references the affected API in {', '.join(refs)}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requirements", default="audit-requirements.txt")
    args = ap.parse_args()
    exceptions = json.loads((ROOT / "security" / "audit_exceptions.json").read_text())["exceptions"]
    cmd = [sys.executable, "-m", "pip_audit", "--no-deps", "--format", "json", "-r", args.requirements]
    out = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    if out.returncode not in (0, 1) or not out.stdout.strip():
        print(out.stderr, file=sys.stderr)
        return 2
    problems = evaluate(json.loads(out.stdout), exceptions, dt.datetime.now(dt.UTC).date())
    for p in problems:
        print("AUDIT:", p)
    n = sum(len(d.get("vulns", [])) for d in json.loads(out.stdout).get("dependencies", []))
    print(f"{n} known vulnerabilities, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
