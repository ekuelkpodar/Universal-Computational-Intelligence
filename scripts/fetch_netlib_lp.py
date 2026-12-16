"""Download the Netlib LP problems used by the external validation suite into a git-ignored cache.

Optimal objective values come from netlib's ``lp/data/readme`` (D. M. Gay); the problem data from the SuiteSparse
Matrix Collection's LPnetlib group (the same problems as ``minimize c'x + z0 s.t. Ax = b, lo <= x <= hi``, CC-BY 4.0),
which avoids netlib's compressed MPS format. The readme states no licence, so neither is committed: files go to
``validation/reference_data/netlib_lp/cache/`` and are checked against the SHA-256 hashes committed in
``validation/reference_data/netlib_lp/MANIFEST.json``. ``--update-manifest`` records new hashes instead.

    python scripts/fetch_netlib_lp.py [--update-manifest]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

# Every problem in the readme's summary table with at most 1000 columns and 10000 nonzeros and a plain optimal value,
# except BOEING1, BOEING2 and FORPLAN, which the SuiteSparse LPnetlib group does not include (HTTP 404).
PROBLEMS = ["ADLITTLE", "AFIRO", "AGG", "AGG2", "AGG3", "BANDM", "BEACONFD", "BLEND", "BORE3D",
            "BRANDY", "CAPRI", "DEGEN2", "E226", "ETAMACRO", "FFFFF800", "FINNIS", "GROW15", "GROW22",
            "GROW7", "ISRAEL", "KB2", "LOTFI", "PILOT4", "RECIPE", "SC105", "SC205", "SC50A", "SC50B", "SCAGR25",
            "SCAGR7", "SCFXM1", "SCFXM2", "SCORPION", "SCSD1", "SCTAP1", "SHARE1B", "SHARE2B", "STAIR", "STOCFOR1",
            "TUFF", "VTP.BASE"]
README = "https://netlib.org/lp/data/readme"
SUITESPARSE = "https://sparse.tamu.edu/MM/LPnetlib"
ROOT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "netlib_lp"
LICENSE = ("Problem data: SuiteSparse Matrix Collection (LPnetlib group), CC-BY 4.0, https://sparse.tamu.edu/about; "
           "cite Davis & Hu (2011), ACM TOMS 38(1). Optimal values: netlib lp/data/readme (D. M. Gay), no licence "
           "stated. Not stored in this repository.")


def suitesparse_name(problem: str) -> str:
    return "lp_" + problem.lower().replace(".", "_")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ucip-reference-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310: fixed https URLs
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()
    man_path = ROOT / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"files": {}}
    cache = ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    targets = {"readme": README, **{f"{suitesparse_name(p)}.tar.gz": f"{SUITESPARSE}/{suitesparse_name(p)}.tar.gz"
                                    for p in PROBLEMS}}
    files = {}
    for rel, url in targets.items():
        data = _get(url)
        ok = b"PROBLEM SUMMARY TABLE" in data if rel == "readme" else data[:2] == b"\x1f\x8b"
        if not ok:
            print(f"unexpected content from {url}", file=sys.stderr)
            return 1
        digest = hashlib.sha256(data).hexdigest()
        known = man["files"].get(rel, {}).get("sha256")
        if known and known != digest and not args.update_manifest:
            print(f"{rel} differs from the manifest hash; review upstream and rerun with --update-manifest",
                  file=sys.stderr)
            return 1
        (cache / rel).write_bytes(data)
        files[rel] = {"url": url, "sha256": digest, "bytes": len(data)}
        print(f"{rel} {len(data)} bytes")
    if args.update_manifest or not man_path.exists():
        man_path.write_text(json.dumps({"source": "netlib lp/data and SuiteSparse Matrix Collection LPnetlib",
                                        "license": LICENSE, "fetched": dt.date.today().isoformat(),
                                        "files": files}, indent=2) + "\n")
        print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
