"""Fail when detect-secrets finds a likely credential in the repository (used by CI).

Usage: ``python scripts/scan_secrets.py``. Generated and vendored files are excluded. A real finding must be
removed from the code and the credential rotated, never allow-listed.
"""

from __future__ import annotations

import json
import subprocess  # nosec B404: runs the detect-secrets CLI with a fixed argument list
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Reference-data manifests hold SHA-256 hashes (high-entropy hex by design); tests/validation pins their structure
# and checks every hash against its file, so nothing else can live there. Generated study outputs hold evidence
# digests; tests/unit/test_study_outputs_digests_only.py requires every 64-hex string in them to sit in a digest
# field, so a credential pasted there still fails CI.
EXCLUDE = (r"(^|/)(node_modules|dist|\.venv|notebooks|\.git)/|package-lock\.json$|\.ipynb$"
           r"|^validation/reference_data/[^/]+/MANIFEST\.json$"
           r"|^docs/validation/structural_change[a-z_]*/(results\.json|replay\.json|REPORT\.md)$"
           r"|^docs/validation/coverage/(registry\.json|REPORT\.md)$"
           r"|^docs/validation/release/(provenance\.json|REPORT\.md)$")


def main() -> int:
    proc = subprocess.run([sys.executable, "-m", "detect_secrets", "scan", "--exclude-files", EXCLUDE],  # nosec B603
                          cwd=ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        return 2
    results = json.loads(proc.stdout)["results"]
    for path, items in sorted(results.items()):
        for item in items:
            print(f"{path}:{item['line_number']}: possible {item['type']}")
    if results:
        print(f"{sum(map(len, results.values()))} possible secret(s) found", file=sys.stderr)
        return 1
    print("no secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
