"""Verify a UCIP research bundle offline. Standard library only: this file is copied into every bundle.

Usage (from anywhere, no network, no UCIP install needed):

    python -I verify.py [BUNDLE_DIR] [--deep]

Checks, each reported separately:

1. ``ro-crate-metadata.json`` parses and has an RO-Crate 1.1 metadata descriptor and root dataset.
2. Every line of ``MANIFEST.sha256`` matches the file's SHA-256, and no file is present without being listed.
3. Every ``File`` entity in the crate exists, and its ``sha256`` and ``contentSize`` match.
4. Evidence-chain references resolve inside the bundle: required jobs, the evaluation plan, and the
   evidence artifact (or an explicit exclusion with its reason).
5. ``--deep``: if the ``ucip`` package can be imported, re-derive every recorded held-out score from the
   evidence artifact bytes. Otherwise the check is reported as ``skipped``, never as passed.

Exit status 0 only if no check failed.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

VERIFIER_VERSION = "ucip.bundle-verify/1"


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root: str, deep: bool = False) -> dict:
    checks: dict[str, dict] = {}
    root = os.path.abspath(root)
    meta_path = os.path.join(root, "ro-crate-metadata.json")
    try:
        with open(meta_path, encoding="utf-8") as fh:
            crate = json.load(fh)
        graph = {e["@id"]: e for e in crate["@graph"]}
        desc = graph["ro-crate-metadata.json"]
        ok = (crate.get("@context") == "https://w3id.org/ro/crate/1.1/context"
              and desc.get("about", {}).get("@id") == "./" and "./" in graph)
        checks["crate_metadata"] = {"status": "passed" if ok else "failed"}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"verifier": VERIFIER_VERSION, "ok": False, "checks": {"crate_metadata": {"status": "failed",
                                                                                         "error": str(exc)}}}

    # 2. manifest
    listed: dict[str, str] = {}
    bad, missing = [], []
    try:
        with open(os.path.join(root, "MANIFEST.sha256"), encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    digest, rel = line.rstrip("\n").split("  ", 1)
                    listed[rel] = digest
    except (OSError, ValueError) as exc:
        checks["manifest"] = {"status": "failed", "error": str(exc)}
    else:
        for rel, digest in listed.items():
            p = os.path.join(root, rel)
            if os.path.normpath(p).startswith(root + os.sep) is False:
                bad.append({"file": rel, "issue": "path escapes the bundle"})
            elif not os.path.isfile(p):
                missing.append(rel)
            elif _sha(p) != digest:
                bad.append({"file": rel, "issue": "sha256 mismatch"})
        present = set()
        for d, _, files in os.walk(root):
            for f in files:
                present.add(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/"))
        unlisted = sorted(present - set(listed) - {"MANIFEST.sha256"})
        checks["manifest"] = {"status": "passed" if not (bad or missing or unlisted) else "failed",
                              "n_files": len(listed), "mismatched": bad, "missing": missing, "unlisted": unlisted}

    # 3. file entities
    ent_bad = []
    for eid, e in graph.items():
        types = e.get("@type")
        if (types == "File" or (isinstance(types, list) and "File" in types)) and not eid.startswith(("http:", "https:", "#")):
            p = os.path.join(root, eid)
            if not os.path.isfile(p):
                ent_bad.append({"file": eid, "issue": "missing"})
                continue
            if e.get("sha256") and _sha(p) != e["sha256"]:
                ent_bad.append({"file": eid, "issue": "sha256 mismatch"})
            if e.get("contentSize") is not None and int(e["contentSize"]) != os.path.getsize(p):
                ent_bad.append({"file": eid, "issue": "size mismatch"})
    checks["file_entities"] = {"status": "passed" if not ent_bad else "failed", "issues": ent_bad}

    # 4. chain references
    ref_bad = []
    try:
        with open(os.path.join(root, "evidence_chains.json"), encoding="utf-8") as fh:
            chains = json.load(fh)
        for ch in chains.get("chains", []):
            for jid in ch.get("required_jobs") or []:
                if not os.path.isfile(os.path.join(root, "jobs", f"{jid}.json")):
                    ref_bad.append({"chain": ch.get("candidate"), "missing": f"jobs/{jid}.json"})
            plan = ch.get("plan") or {}
            if plan.get("id") and not os.path.isfile(os.path.join(root, "evaluation_plan.json")):
                ref_bad.append({"chain": ch.get("candidate"), "missing": "evaluation_plan.json"})
        ev = chains.get("evidence_artifact") or {}
        if ev.get("sha256") and not ev.get("excluded"):
            p = os.path.join(root, "artifacts", ev["sha256"] + ".json")
            if not os.path.isfile(p) or _sha(p) != ev["sha256"]:
                ref_bad.append({"missing": f"evidence artifact {ev['sha256']}"})
        checks["chain_references"] = {"status": "passed" if not ref_bad else "failed", "issues": ref_bad,
                                      "n_chains": len(chains.get("chains", []))}
    except (OSError, ValueError) as exc:
        checks["chain_references"] = {"status": "failed", "error": str(exc)}

    # 5. deep re-derivation
    if deep:
        try:
            from ucip.discovery.scoring import recompute_from_evidence  # optional dependency
        except ImportError:
            checks["recompute_scores"] = {"status": "skipped", "reason": "ucip is not importable here"}
        else:
            try:
                with open(os.path.join(root, "investigation.json"), encoding="utf-8") as fh:
                    inv = json.load(fh)
                ev = (inv.get("holdout") or {}).get("evidence") or {}
                with open(os.path.join(root, "artifacts", f"{ev['sha256']}.json"), "rb") as fh:
                    data = fh.read()
                vals = {c["name"]: c.get("validation") or {} for c in inv.get("candidates") or []}
                r = recompute_from_evidence(data, vals)
                checks["recompute_scores"] = {"status": "passed" if r.get("agrees") else "failed",
                                              "checked": r.get("checked"), "mismatches": r.get("mismatches")}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                checks["recompute_scores"] = {"status": "failed", "error": str(exc)}
    ok = all(c["status"] != "failed" for c in checks.values())
    return {"verifier": VERIFIER_VERSION, "bundle": root, "ok": ok, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    deep = "--deep" in args
    args = [a for a in args if a != "--deep"]
    root = args[0] if args else os.path.dirname(os.path.abspath(__file__))
    res = verify(root, deep=deep)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
