"""Download the NIST Statistical Reference Datasets (StRD) used by the external validation suite.

The files are works of the U.S. Government (public domain). They are stored unmodified under
``validation/reference_data/nist_strd`` with a manifest of source URLs and SHA-256 hashes, so the validation run is
offline and any change to a file is detected. Run again only to refresh the copies; the manifest records what was
fetched and when.

    python scripts/fetch_nist_strd.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE = "https://www.itl.nist.gov/div898/strd"
SETS = {
    "lls": (f"{BASE}/lls/data/LINKS/DATA", ["Norris", "Pontius", "NoInt1", "NoInt2", "Filip", "Longley",
                                             "Wampler1", "Wampler2", "Wampler3", "Wampler4", "Wampler5"]),
    "nls": (f"{BASE}/nls/data/LINKS/DATA", ["Misra1a", "Chwirut2", "Chwirut1", "Lanczos3", "Gauss1", "Gauss2",
                                             "DanWood", "Misra1b", "Kirby2", "Hahn1", "Nelson", "MGH17", "Lanczos1",
                                             "Lanczos2", "Gauss3", "Misra1c", "Misra1d", "Roszman1", "ENSO", "MGH09",
                                             "Thurber", "BoxBOD", "Rat42", "MGH10", "Eckerle4", "Rat43", "Bennett5"]),
    "univ": (f"{BASE}/univ/data", ["PiDigits", "Lottery", "Lew", "Mavro", "Michelso", "NumAcc1", "NumAcc2",
                                    "NumAcc3", "NumAcc4"]),
    "anova": (f"{BASE}/anova", ["SiRstv", "SmLs01", "SmLs02", "SmLs03", "AtmWtAg", "SmLs04", "SmLs05", "SmLs06",
                                 "SmLs07", "SmLs08", "SmLs09"]),
    "mcmc": (f"{BASE}/mcmc", ["mcmc01", "mcmc02", "mcmc03", "mcmc04", "mcmc05", "mcmc06"]),
}
OUT = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "nist_strd"


def main() -> int:
    manifest = {"source": "NIST Statistical Reference Datasets, https://www.itl.nist.gov/div898/strd/",
                "license": "Public domain (work of the U.S. Government, 17 U.S.C. 105)",
                "fetched": dt.date.today().isoformat(), "files": {}}
    for kind, (base, names) in SETS.items():
        (OUT / kind).mkdir(parents=True, exist_ok=True)
        for name in names:
            url = f"{base}/{name}.dat"
            req = urllib.request.Request(url, headers={"User-Agent": "ucip-reference-data-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:  # nosec B310: fixed https URL on nist.gov
                data = r.read()
            if not data.startswith(b"NIST/ITL StRD") and b"Certified Values" not in data[:4000]:
                print(f"unexpected content from {url}", file=sys.stderr)
                return 1
            (OUT / kind / f"{name}.dat").write_bytes(data)
            manifest["files"][f"{kind}/{name}.dat"] = {"url": url, "sha256": hashlib.sha256(data).hexdigest(),
                                                       "bytes": len(data)}
            print(f"{kind}/{name}.dat {len(data)} bytes")
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
