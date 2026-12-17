"""Download GeographicLib's geodesic and transverse Mercator test sets into a git-ignored cache.

``GeodTest-short.dat.gz`` (C. F. F. Karney, *Test set for geodesics*, 2010, DOI 10.5281/zenodo.32156; 1/50 of
the full set) holds 10,000 WGS84 geodesics computed in 100-digit arithmetic; ``TMcoords.dat.gz`` (C. F. F. Karney,
*Test data for the transverse Mercator projection*, 2009, DOI 10.5281/zenodo.32470) holds 287,000 points with
their transverse Mercator coordinates (WGS84, scale 0.9996) computed in 80-digit arithmetic. No licence is stated
next to the files, so they are not committed: they go to ``validation/reference_data/geodtest/cache/`` and are
checked against the SHA-256 hashes committed in ``validation/reference_data/geodtest/MANIFEST.json``.
``--update-manifest`` records new hashes instead.

    python scripts/fetch_geodtest.py [--update-manifest]
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE = "https://downloads.sourceforge.net/project/geographiclib/testdata"
FILES = {"GeodTest-short.dat.gz": 10, "TMcoords.dat.gz": 6}  # columns per line
ROOT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "geodtest"
LICENSE = ("C. F. F. Karney, Test set for geodesics (2010), DOI 10.5281/zenodo.32156, and Test data for the "
           "transverse Mercator projection (2009), DOI 10.5281/zenodo.32470, distributed with GeographicLib "
           "(https://sourceforge.net/projects/geographiclib/files/testdata/). No licence is stated next to the files. "
           "Not stored in this repository.")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ucip-reference-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310: fixed https URL
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()
    man_path = ROOT / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"files": {}}
    files = {}
    (ROOT / "cache").mkdir(parents=True, exist_ok=True)
    for rel, ncol in FILES.items():
        url = f"{BASE}/{rel}"
        data = _get(url)
        first = gzip.decompress(data)[:400].split(b"\n", 1)[0].split()
        if data[:2] != b"\x1f\x8b" or len(first) != ncol:
            print(f"unexpected content from {url}", file=sys.stderr)
            return 1
        digest = hashlib.sha256(data).hexdigest()
        known = man["files"].get(rel, {}).get("sha256")
        if known and known != digest and not args.update_manifest:
            print(f"{rel} differs from the manifest hash; review upstream and rerun with --update-manifest",
                  file=sys.stderr)
            return 1
        (ROOT / "cache" / rel).write_bytes(data)
        files[rel] = {"url": url, "sha256": digest, "bytes": len(data)}
        print(f"{rel} {len(data)} bytes")
    if args.update_manifest or set(files) != set(man["files"]):
        man_path.write_text(json.dumps({"source": "GeographicLib test data, https://sourceforge.net/projects/geographiclib/",
                                        "license": LICENSE, "fetched": dt.date.today().isoformat(), "files": files},
                                       indent=2) + "\n")
        print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
