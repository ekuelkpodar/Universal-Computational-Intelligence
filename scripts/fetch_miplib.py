"""Download the MIPLIB 2017 instances used by the external validation suite into a git-ignored cache.

Optimal objective values come from the MIPLIB 2017 solution file ``miplib2017-v38.solu`` (``=opt=`` lines); the
instances are the collection's ``.mps.gz`` files. The MIPLIB site states no licence for them, so neither is committed:
files go to ``validation/reference_data/miplib/cache/`` and are checked against the SHA-256 hashes committed in
``validation/reference_data/miplib/MANIFEST.json``. ``--update-manifest`` records new hashes instead.

    python scripts/fetch_miplib.py [--update-manifest]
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

# Every instance of the MIPLIB 2017 collection that the collection table (https://miplib.zib.de/tag_collection.html,
# read 2026-12-16) marks "easy", with at most 500 variables and 5000 nonzeros, and that miplib2017-v38.solu marks
# =opt=. Chosen by that rule alone, before any was solved here.
INSTANCES = ["noswot", "gen-ip002", "gen-ip021", "gen-ip036", "gen-ip054", "gen-ip016", "pk1", "neos-1425699",
             "blend2", "gr4x6", "enlight8", "p0201", "nsa", "markshare1", "mas74", "markshare_4_0", "nexp-50-20-1-1",
             "k16x240b", "22433", "neos-1430701", "mas76", "gt2", "23588", "ran13x13", "rlp1", "neos5", "flugpl",
             "enlight_hard", "timtab1CUTS", "beavma", "markshare_5_0", "neos-3611447-jijia", "neos-3046601-motu",
             "neos-3611689-kaihu", "neos-3610040-iskar", "neos-5192052-neckar", "neos-5140963-mincio",
             "neos-3046615-murg", "neos-3754480-nidda", "neos16", "b-ball", "mad", "bppc8-02", "glass4",
             "supportcase16", "supportcase14", "supportcase26", "f2gap40400", "graphdraw-domain",
             "graphdraw-gemcutter", "gsvm2rl3", "timtab1", "ej", "assign1-5-8", "control30-3-2-3"]
SOLU = "https://miplib.zib.de/downloads/miplib2017-v38.solu"
INSTANCE_URL = "https://miplib.zib.de/WebData/instances/{}.mps.gz"
ROOT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "miplib"
LICENSE = ("MIPLIB 2017 (Gleixner et al. 2021, Mathematical Programming Computation 13:443-490), "
           "https://miplib.zib.de/. The site states no licence for the instance files or the solution file. "
           "Not stored in this repository.")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ucip-reference-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310: fixed https URLs
        return r.read()


def _looks_right(rel: str, data: bytes) -> bool:
    if rel.endswith(".solu"):
        return b"=opt=" in data
    if data[:2] != b"\x1f\x8b":
        return False
    head = gzip.decompress(data)[:4096]
    return b"ROWS" in head


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()
    man_path = ROOT / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"files": {}}
    cache = ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    targets = {"miplib2017-v38.solu": SOLU, **{f"{n}.mps.gz": INSTANCE_URL.format(n) for n in INSTANCES}}
    files = {}
    for rel, url in targets.items():
        data = _get(url)
        if not _looks_right(rel, data):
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
        man_path.write_text(json.dumps({"source": "MIPLIB 2017 collection, https://miplib.zib.de/",
                                        "license": LICENSE, "fetched": dt.date.today().isoformat(),
                                        "files": files}, indent=2) + "\n")
        print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
