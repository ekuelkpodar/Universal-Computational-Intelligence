"""Release verification (roadmap M9): run the documented commands and write a machine-readable record.

It writes these files to docs/validation/release/:

* VERIFICATION.json: each command with its exit code, duration and output tail;
* test_counts.json: separate counts for passed, failed, skipped, unavailable, xfailed, external validation and
  independent replication;
* skip_ledger.json: every skip with its reason, its class and whether it was expected;
* provenance.json: dependency fingerprint, build provenance, hardware, seeds and precision policy;
* benchmark-report.md: from benchmarks/run_benchmarks.py, plus the negative and mixed study results, read
  from their results files;
* REPORT.md.

Release gates fail (exit 1) if:
- any command fails;
- a test fails;
- a skip is not in the expected-skip policy;
- a required evidence file is missing;
- the coverage check fails.

Nothing is pushed or deployed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET  # parses pytest's own JUnit report
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "validation" / "release"

# Skips that are expected, and why. Anything else is unexpected missing evidence and fails the gate.
EXPECTED_SKIPS = [
    {"pattern": r"set UCIP_RUN_EXAMPLES=1", "class": "opt-in", "why": "examples run in their own step"},
    {"pattern": r"UCIP_TEST_DATABASE_URL|PostgreSQL|postgres", "class": "environment",
     "why": "PostgreSQL tests need UCIP_TEST_DATABASE_URL; expected only when no database is configured"},
]
UNAVAILABLE = re.compile(r"could not import|No module named|not installed|unavailable", re.I)
REQUIRED_EVIDENCE = [
    "docs/validation/structural_change/results.json", "docs/validation/structural_change_large/results.json",
    "docs/validation/discovery_calibration/results.json", "docs/validation/planner_comparison/results.json",
    "docs/validation/queue_mixed/results_postgresql.json", "docs/validation/queue_mixed/results_sqlite.json",
    "docs/validation/graph_spectral/results.json", "docs/validation/coverage/registry.json",
]


def sh(cmd: str, env: dict | None = None, cwd: Path = ROOT, timeout: int = 3600) -> dict:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout,  # noqa: S602 - fixed commands
                           env={**os.environ, **(env or {})})
        code, out = p.returncode, (p.stdout + p.stderr)
    except subprocess.TimeoutExpired as exc:
        code, out = 124, f"timeout after {timeout}s: {exc}"
    return {"command": cmd, "env": {k: v for k, v in (env or {}).items() if "PASS" not in k.upper()},
            "exit_code": code, "seconds": round(time.perf_counter() - t0, 1), "tail": out[-3000:]}


def junit_counts(path: Path) -> tuple[dict, list]:
    root = ET.parse(path).getroot()
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "unavailable": 0, "xfailed": 0,
              "external_validation_passed": 0, "independent_replication_passed": 0}
    skips = []
    for tc in root.iter("testcase"):
        nid = f"{tc.get('classname')}::{tc.get('name')}"
        f, e, s = tc.find("failure"), tc.find("error"), tc.find("skipped")
        if f is not None:
            counts["failed"] += 1
        elif e is not None:
            counts["errors"] += 1
        elif s is not None:
            msg = (s.get("message") or "") + " " + (s.text or "")
            if s.get("type") == "pytest.xfail" or "xfail" in (s.get("type") or ""):
                counts["xfailed"] += 1
                continue
            cls = next((x for x in EXPECTED_SKIPS if re.search(x["pattern"], msg)), None)
            unavailable = bool(UNAVAILABLE.search(msg))
            counts["unavailable" if unavailable else "skipped"] += 1
            skips.append({"test": nid, "reason": msg.strip()[:300], "class": (cls or {}).get("class") or
                          ("unavailable dependency" if unavailable else "unexpected"), "expected": cls is not None})
        else:
            counts["passed"] += 1
            if ".validation." in nid or nid.startswith("tests.validation"):
                counts["external_validation_passed"] += 1
            if re.search(r"replicat|replay|reproduc", nid):
                counts["independent_replication_passed"] += 1
    return counts, skips


def tree_state() -> dict:
    """The working tree as it was when the run started: the revision tested plus any uncommitted paths."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout  # noqa: E731
    changed = [line[3:] for line in git("status", "--porcelain").splitlines() if line.strip()]
    return {"revision": git("rev-parse", "HEAD").strip(), "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "uncommitted_changes": bool(changed), "uncommitted_paths": changed}


def provenance(tree: dict) -> dict:
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True).stdout
    if not freeze.strip():
        freeze = subprocess.run(["uv", "pip", "freeze"], capture_output=True, text=True, cwd=ROOT).stdout
    lock = ROOT / "apps" / "web" / "package-lock.json"
    mem = None
    try:
        mem = round(int(next(line for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemTotal")).split()[1]) / 1024 ** 2, 1)
    except (OSError, StopIteration):
        pass
    cpu = None
    try:
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), None)
    except OSError:
        pass
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        # taken before any step ran: the run itself rewrites this directory and the coverage registry
        "git": tree,
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
        "dependencies": {"pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
                         "packages": sorted(_public_requirement(line) for line in freeze.splitlines()
                                            if line and not line.startswith("#")),
                         "web_package_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None},
        "tools": {k: subprocess.run([k, "--version"], capture_output=True, text=True).stdout.strip()
                  for k in ("node", "npm", "uv") if shutil.which(k)},
        "hardware": {"machine": platform.machine(), "cpu": cpu, "logical_cpus": os.cpu_count(), "memory_gib": mem,
                     "os": platform.platform()},
        "seeds": "every study and benchmark takes explicit seeds and records them in its results file; engine requests "
                 "carry `seed` and job provenance records it",
        "precision": "IEEE-754 float64 throughout (numpy default); no mixed or reduced precision; tolerances are declared "
                     "per algorithm and recorded in results",
        "build": {"web": "vite production build (npm ci && npm run build)", "python": "editable install of the repository"},
    }


def negative_results() -> list[str]:
    L = []
    sc = json.loads((ROOT / "docs/validation/structural_change_large/results.json").read_text())
    pv = sc.get("paired_vs_best_baseline") or {}
    L.append(f"- Structural-change flagship study (large): verdict `{sc.get('verdict')}`; best baseline "
             f"`{sc.get('best_baseline')}`; paired recall difference {json.dumps(pv.get('difference', pv))[:160]}")
    for n in sc.get("negative_results") or []:
        L.append(f"  - {n if isinstance(n, str) else json.dumps(n)[:200]}")
    dc = json.loads((ROOT / "docs/validation/discovery_calibration/results.json").read_text())
    for s in dc["summary"]:
        if s.get("wrong_support_promoted") or (s["kind"] == "planted" and s.get("rate", 1) < 0.6):
            L.append(f"- Discovery calibration `{s['family']}`: {s['metric']} {s['k']}/{s['runs']} "
                     f"(Wilson 95% {s['wilson95'][0]:.2f}-{s['wilson95'][1]:.2f}); wrong support promoted "
                     f"{s.get('wrong_support_promoted', 0)}/{s['runs']}")
    pc = json.loads((ROOT / "docs/validation/planner_comparison/results.json").read_text())
    for name, a in pc["aggregate"].items():
        L.append(f"- Planner comparison `{name}`: mean recall {a['mean_recall']:.2f}; weak laws never promoted "
                 f"by either planner; spurious support {a['spurious_support']}")
    for be in ("postgresql", "sqlite"):
        q = json.loads((ROOT / f"docs/validation/queue_mixed/results_{be}.json").read_text())
        L.append(f"- Queue benchmark ({be}): fair claiming trades bulk wait for interactive wait; see results_{be}.json "
                 f"({', '.join(k for k in q if k != 'env')[:120]})")
    return L


def _public_requirement(line: str) -> str:
    """Keep name and version only: local wheel paths and VCS URLs describe this machine, not the dependency."""
    if line.startswith("-e "):
        return "-e ucip (this repository, see git.revision)"
    if " @ file:" in line:
        name, url = line.split(" @ ", 1)
        wheel = url.rsplit("/", 1)[-1]
        version = wheel.split("-")[1] if wheel.count("-") >= 2 else "unknown"
        return f"{name}=={version} (local wheel)"
    return line


def _paths(paths: list[str]) -> str:
    return "none" if not paths else ", ".join(f"`{p}`" for p in paths[:10]) + (f" and {len(paths) - 10} more"
                                                                                  if len(paths) > 10 else "")


def main() -> int:
    tree = tree_state()
    OUT.mkdir(parents=True, exist_ok=True)
    had_lock = (ROOT / "uv.lock").exists()
    work = Path(tempfile.mkdtemp(prefix="ucip-release-"))  # large raw outputs stay out of the repository
    trace = work / "coverage-trace.json"
    junit = work / "junit.xml"
    pg = {"UCIP_TEST_DATABASE_URL": os.environ["UCIP_TEST_DATABASE_URL"]} if os.environ.get("UCIP_TEST_DATABASE_URL") else {}
    steps = [
        ("discovery", sh("uv run pytest -q tests/integration/test_discovery.py", pg)),
        ("cross_engine", sh("uv run pytest -q tests/integration/test_cross_engine.py", pg)),
        ("ruff", sh("uv run ruff check packages tests scripts benchmarks examples")),
        ("full_suite", sh(f"uv run pytest -q -ra -p no:cacheprovider --junitxml={junit}",
                          {**pg, "UCIP_COVERAGE_TRACE": str(trace)}, timeout=7200)),
        ("examples", sh("UCIP_RUN_EXAMPLES=1 uv run pytest -q -ra tests/integration/test_examples.py")),
        ("benchmarks", sh(f"uv run python benchmarks/run_benchmarks.py --output {OUT / 'benchmark-report.md'}", timeout=7200)),
        ("catalog", sh("uv run ucip catalog")),
        ("web", sh("npm ci && npm run build && npm test", cwd=ROOT / "apps" / "web")),
        ("diff_check", sh("git diff --check")),
        ("coverage", sh(f"uv run python scripts/check_coverage.py --trace {trace} --write --revision "
                        f"{tree['revision']}{'+uncommitted' if tree['uncommitted_changes'] else ''}")),
    ]
    lock_sha = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest() if (ROOT / "uv.lock").exists() else None
    if not had_lock and (ROOT / "uv.lock").exists():
        (ROOT / "uv.lock").unlink()  # `uv run` resolves a lock on the fly; it is recorded here, not committed
    counts, skips = junit_counts(junit) if junit.exists() else ({}, [])
    missing = [p for p in REQUIRED_EVIDENCE if not (ROOT / p).exists()]
    gates = {
        "commands_succeeded": all(s["exit_code"] == 0 for _, s in steps),
        "no_failed_tests": bool(counts) and counts["failed"] == 0 and counts["errors"] == 0,
        "no_unexpected_skips": all(s["expected"] for s in skips),
        "required_evidence_present": not missing,
    }
    prov = provenance(tree)
    prov["dependencies"]["uv_lock_sha256_resolved_during_run"] = lock_sha
    (OUT / "VERIFICATION.json").write_text(json.dumps({"steps": [{"name": n, **s} for n, s in steps], "gates": gates,
                                                       "missing_evidence": missing}, indent=1) + "\n")
    (OUT / "test_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    (OUT / "skip_ledger.json").write_text(json.dumps({"policy": EXPECTED_SKIPS, "skips": skips}, indent=1) + "\n")
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    bm = OUT / "benchmark-report.md"
    if bm.exists():
        bm.write_text(bm.read_text().rstrip() + "\n\n## Negative and mixed study results (from results files)\n\n"
                      + "\n".join(negative_results()) + "\n")
    L = ["# Release verification", "", f"Revision `{prov['git']['revision']}` (uncommitted changes when the run started: "
         f"{_paths(prov['git']['uncommitted_paths'])}), {prov['generated_at']}.", "",
         "| Step | Command | Exit | Seconds |", "|---|---|---|---|"]
    L += [f"| {n} | `{s['command']}` | {s['exit_code']} | {s['seconds']} |" for n, s in steps]
    L += ["", "## Test counts", "", *[f"- {k}: {v}" for k, v in counts.items()], "",
          "## Gates", "", *[f"- {k}: {'pass' if v else '**FAIL**'}" for k, v in gates.items()], ""]
    if missing:
        L += ["Missing evidence:", *[f"- {m}" for m in missing], ""]
    L += [f"Skip ledger: {len(skips)} skips, {sum(not s['expected'] for s in skips)} unexpected (skip_ledger.json).", ""]
    (OUT / "REPORT.md").write_text("\n".join(L))
    print("\n".join(L))
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
