"""Download the IVP test set problem files used by the external validation suite into a git-ignored cache.

The Test Set for IVP Solvers (https://archimede.uniba.it/~testset/) is licensed for research use only and grants no
redistribution right, so its files are not committed. This script fetches them into
``validation/reference_data/ivp_testset/cache/`` and checks each against the SHA-256 hash committed in
``validation/reference_data/ivp_testset/MANIFEST.json``; a file that differs is rejected. ``--update-manifest``
records new hashes instead (use it only after reviewing an upstream change).

    python scripts/fetch_ivp_testset.py [--update-manifest]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE = "https://archimede.uniba.it/~testset/src/problems"
PROBLEMS = ["hires", "rober", "orego", "vdpol", "e5", "pollu"]
ROOT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "ivp_testset"
LICENSE = ("Copyright DM (University of Bari), INdAM, SMC and STW; non-exclusive license to use free of charge for "
           "research purposes; no redistribution grant. Not stored in this repository. Terms: "
           "https://archimede.uniba.it/~testset/testsetivpsolvers/?page_id=34")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()
    man_path = ROOT / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"files": {}}
    (ROOT / "cache").mkdir(parents=True, exist_ok=True)
    files = {}
    for name in PROBLEMS:
        url = f"{BASE}/{name}.f"
        req = urllib.request.Request(url, headers={"User-Agent": "ucip-reference-data-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:  # nosec B310: fixed https URL
            data = r.read()
        if b"Test Set for IVP solvers" not in data[:2000] or b"subroutine solut" not in data:
            print(f"unexpected content from {url}", file=sys.stderr)
            return 1
        digest = hashlib.sha256(data).hexdigest()
        known = man["files"].get(f"{name}.f", {}).get("sha256")
        if known and known != digest and not args.update_manifest:
            print(f"{name}.f differs from the manifest hash; review upstream and rerun with --update-manifest",
                  file=sys.stderr)
            return 1
        (ROOT / "cache" / f"{name}.f").write_bytes(data)
        files[f"{name}.f"] = {"url": url, "sha256": digest, "bytes": len(data)}
        print(f"{name}.f {len(data)} bytes")
    if args.update_manifest or not man_path.exists():
        man_path.write_text(json.dumps({"source": "Test Set for IVP Solvers, https://archimede.uniba.it/~testset/",
                                        "license": LICENSE, "fetched": dt.date.today().isoformat(),
                                        "files": files}, indent=2) + "\n")
        print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
