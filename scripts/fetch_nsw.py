"""Download the LaLonde / Dehejia-Wahba NSW job-training data into a git-ignored cache.

The files are Rajeev Dehejia's public copies (https://users.nber.org/~rdehejia/nswdata2.html) of the National
Supported Work (NSW) male samples used by LaLonde (1986, *American Economic Review* 76:604) and Dehejia & Wahba
(1999, *JASA* 94:1053; 2002, *Review of Economics and Statistics* 84:151), and LaLonde's CPS-1 and PSID-1
comparison groups. The page distributes them "for attributable non-commercial use (CC by NC)" and asks users to
cite those three papers. This repository is not a non-commercial distribution channel, so the files are not
committed: they go to ``validation/reference_data/nsw/cache/`` and are checked against the SHA-256 hashes committed
in ``validation/reference_data/nsw/MANIFEST.json``. ``--update-manifest`` records new hashes instead.

    python scripts/fetch_nsw.py [--update-manifest]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE = "https://users.nber.org/~rdehejia/data"
FILES = {"nsw_treated.txt": 9, "nsw_control.txt": 9, "nswre74_treated.txt": 10, "nswre74_control.txt": 10,
         "cps_controls.txt": 10, "psid_controls.txt": 10}  # columns per row
ROOT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "nsw"
LICENSE = ("NSW data files from Rajeev Dehejia, https://users.nber.org/~rdehejia/nswdata2.html, distributed "
           "\"for attributable non-commercial use (CC by NC)\"; cite LaLonde (1986), Dehejia & Wahba (1999) and "
           "Dehejia & Wahba (2002). Not stored in this repository.")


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
        try:
            first = data.decode("ascii").strip().split("\n", 1)[0].split()
            [float(v) for v in first]
        except (UnicodeDecodeError, ValueError):
            first = []
        if len(first) != ncol:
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
        man_path.write_text(json.dumps({"source": "Rajeev Dehejia's NSW data page, https://users.nber.org/~rdehejia/nswdata2.html",
                                        "license": LICENSE, "fetched": dt.date.today().isoformat(), "files": files},
                                       indent=2) + "\n")
        print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
