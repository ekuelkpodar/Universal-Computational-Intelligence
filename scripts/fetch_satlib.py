"""Download SATLIB benchmark sets (Hoos & Stützle) into a git-ignored cache.

The uniform random 3-SAT sets at the phase transition (uf*/uuf*: every instance satisfiable / unsatisfiable, as
listed on https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html) and four DIMACS challenge sets whose files state their
status in a comment (AIM, DUBOIS, PHOLE, PRET). SATLIB states no licence, so the archives are not committed: they go
to ``validation/reference_data/satlib/cache/`` and are checked against the SHA-256 hashes committed in
``validation/reference_data/satlib/MANIFEST.json``. ``--update-manifest`` records new hashes instead.

    python scripts/fetch_satlib.py [--update-manifest]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT"
SETS = {  # archive -> path under BASE
    "uf50-218.tar.gz": "RND3SAT", "uuf50-218.tar.gz": "RND3SAT", "uf100-430.tar.gz": "RND3SAT",
    "uuf100-430.tar.gz": "RND3SAT", "uf250-1065.tar.gz": "RND3SAT", "uuf250-1065.tar.gz": "RND3SAT",
    "aim.tar.gz": "DIMACS/AIM", "dubois.tar.gz": "DIMACS/DUBOIS", "pigeon-hole.tar.gz": "DIMACS/PHOLE",
    "pret.tar.gz": "DIMACS/PRET",
}
ROOT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "satlib"
LICENSE = ("SATLIB, H. H. Hoos and T. Stützle, SATLIB: An Online Resource for Research on SAT, in SAT 2000, IOS Press, "
           "pp. 283-292; https://www.cs.ubc.ca/~hoos/SATLIB/. No licence is stated on the site. Not stored in this "
           "repository.")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ucip-reference-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310: fixed https URL
        return r.read()


def _members(data: bytes) -> int:
    """Number of .cnf regular files; the archive is only listed here, never extracted to disk."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        return sum(1 for m in tf.getmembers() if m.isreg() and m.name.endswith(".cnf"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()
    man_path = ROOT / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"files": {}}
    files = {}
    (ROOT / "cache").mkdir(parents=True, exist_ok=True)
    for rel, sub in SETS.items():
        url = f"{BASE}/{sub}/{rel}"
        data = _get(url)
        n = _members(data)
        if data[:2] != b"\x1f\x8b" or n == 0:
            print(f"unexpected content from {url}", file=sys.stderr)
            return 1
        digest = hashlib.sha256(data).hexdigest()
        known = man["files"].get(rel, {}).get("sha256")
        if known and known != digest and not args.update_manifest:
            print(f"{rel} differs from the manifest hash; review upstream and rerun with --update-manifest", file=sys.stderr)
            return 1
        (ROOT / "cache" / rel).write_bytes(data)
        files[rel] = {"url": url, "sha256": digest, "bytes": len(data), "cnf_files": n}
        print(f"{rel} {len(data)} bytes, {n} instances")
    if args.update_manifest or set(files) != set(man["files"]):
        man_path.write_text(json.dumps({"source": "SATLIB benchmark problems, https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html",
                                        "license": LICENSE, "fetched": dt.date.today().isoformat(), "files": files},
                                       indent=2) + "\n")
        print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
