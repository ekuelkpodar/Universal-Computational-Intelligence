"""Generated study outputs are excluded from the secret scan only because every high-entropy string in them is a
named evidence digest. This test enforces that, and also runs the scanner's other detectors on them."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEX = re.compile(r"\b[0-9a-f]{40,}\b")
DIGEST_KEYS = {"digest", "protocol_digest", "results_digest", "data_digest", "labels_digest", "calibration_digest",
               "code_fingerprint"}
STUDIES = sorted(p for p in (ROOT / "docs" / "validation").glob("structural_change*") if p.is_dir())


def _walk(obj, key=None):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, key)
    elif isinstance(obj, str):
        yield key, obj


def test_study_dirs_exist():
    assert STUDIES


def test_json_hex_strings_are_named_digests():
    for d in STUDIES:
        for name in ("results.json", "replay.json"):
            for key, val in _walk(json.loads((d / name).read_text())):
                if HEX.search(val):
                    assert key in DIGEST_KEYS and re.fullmatch(r"[0-9a-f]{64}", val), (d.name, name, key)


def test_report_hex_strings_are_known_digests():
    for d in STUDIES:
        known = {v for k, v in _walk(json.loads((d / "results.json").read_text())) if k in DIGEST_KEYS}
        for m in HEX.findall((d / "REPORT.md").read_text()):
            assert m in known or any(k.startswith(m) for k in known), (d.name, m)


def test_no_other_secret_patterns():
    pat = re.compile(r"(?i)(api[_-]?key|secret|password|token|bearer)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}")
    for d in STUDIES:
        for f in ("results.json", "replay.json", "REPORT.md"):
            assert not pat.search((d / f).read_text()), (d.name, f)
