"""Download the M4 competition data, results and benchmark forecasts into a git-ignored cache.

Source: the organisers' repository https://github.com/Mcompetitions/M4-methods, pinned to commit
6c1067e5a57161249b17289a565178dc7a3fb3ca (Makridakis, Spiliotis & Assimakopoulos, *International Journal of
Forecasting* 34:802 (2018) and 36:54 (2020)). Fetched: the train and test series and ``M4-info.csv``; the
official results workbook ``Evaluation and Ranks.xlsx``; the R code that defines the statistical benchmarks
(``Benchmarks and Evaluation.R``); and the official point forecasts of the benchmarks (``Point Forecasts/
submission-<method>.rar``). The repository states no licence (no LICENSE file, nothing in the README), so the files
are not committed: they go to ``validation/reference_data/m4/cache/`` and are checked against the SHA-256 hashes
committed in ``validation/reference_data/m4/MANIFEST.json``. Nothing is extracted; ``validation/m4.py`` reads the
RAR archives through ``bsdtar -xOf`` into memory. ``--update-manifest`` records new hashes instead.

    python scripts/fetch_m4.py [--update-manifest]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "m4"
# The pinned commit lives in the committed manifest (a full hash, which raw.githubusercontent.com requires)
COMMIT = json.loads((ROOT / "MANIFEST.json").read_text())["commit"]
BASE = f"https://raw.githubusercontent.com/Mcompetitions/M4-methods/{COMMIT}"
FREQS = ("Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly")
BENCHMARKS = ("Naive", "sNaive", "Naive2", "SES", "Holt", "Damped", "Theta", "Com", "ETS", "ARIMA")
FILES = ([f"Dataset/Train/{f}-train.csv" for f in FREQS] + [f"Dataset/Test/{f}-test.csv" for f in FREQS]
         + ["Dataset/M4-info.csv", "Evaluation and Ranks.xlsx", "Benchmarks and Evaluation.R"]
         + [f"Point Forecasts/submission-{b}.rar" for b in BENCHMARKS])
MAGIC = {".csv": None, ".R": None, ".xlsx": b"PK\x03\x04", ".rar": b"Rar!\x1a\x07"}
LICENSE = (f"M4 competition files from https://github.com/Mcompetitions/M4-methods at commit {COMMIT}. The "
           "repository states no licence. Not stored in this repository.")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ucip-reference-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:  # nosec B310: fixed https URL
        return r.read()


def _local(rel: str) -> str:
    return rel.replace("/", "__").replace(" ", "_")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-manifest", action="store_true")
    args = ap.parse_args()
    man_path = ROOT / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"files": {}}
    files = {}
    (ROOT / "cache").mkdir(parents=True, exist_ok=True)
    for rel in FILES:
        url = f"{BASE}/{urllib.parse.quote(rel)}"
        data = _get(url)
        magic = MAGIC[Path(rel).suffix]
        if (magic and not data.startswith(magic)) or (rel.endswith(".csv") and not data[:200].isascii()):
            print(f"unexpected content from {url}", file=sys.stderr)
            return 1
        digest = hashlib.sha256(data).hexdigest()
        known = man["files"].get(rel, {}).get("sha256")
        if known and known != digest and not args.update_manifest:
            print(f"{rel} differs from the manifest hash; review upstream and rerun with --update-manifest",
                  file=sys.stderr)
            return 1
        (ROOT / "cache" / _local(rel)).write_bytes(data)
        files[rel] = {"url": url, "sha256": digest, "bytes": len(data), "cached_as": _local(rel)}
        print(f"{rel} {len(data)} bytes")
    if args.update_manifest or set(files) != set(man["files"]):
        man_path.write_text(json.dumps({"source": "https://github.com/Mcompetitions/M4-methods", "commit": COMMIT,
                                        "license": LICENSE, "fetched": dt.date.today().isoformat(), "files": files},
                                       indent=2) + "\n")
        print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
