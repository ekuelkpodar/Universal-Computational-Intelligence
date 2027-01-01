import datetime as dt
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_python", ROOT / "scripts" / "audit_python.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

EXC = [{"id": "CVE-X", "package": "pillow", "versions": ["13.0.0"], "affected_api": ["ImageMath"],
        "review_by": "2027-01-31"}]
TODAY = dt.date(2026, 12, 30)


def report(name="pillow", version="13.0.0", vid="CVE-X", fix=()):
    return {"dependencies": [{"name": name, "version": version,
                              "vulns": [{"id": vid, "aliases": [], "fix_versions": list(fix)}]}]}


def test_documented_unfixed_vulnerability_is_accepted():
    assert audit.evaluate(report(), EXC, TODAY) == []


def test_unlisted_vulnerability_fails():
    assert audit.evaluate(report(vid="CVE-Y"), EXC, TODAY)


def test_exception_lapses_when_a_fix_exists_or_review_passes_or_version_changes():
    assert any("fix is published" in p for p in audit.evaluate(report(fix=["13.0.1"]), EXC, TODAY))
    assert any("review date" in p for p in audit.evaluate(report(), EXC, dt.date(2027, 2, 1)))
    assert any("does not cover" in p for p in audit.evaluate(report(version="13.1.0"), EXC, TODAY))


def test_exception_lapses_when_ucip_uses_the_affected_api():
    exc = [{**EXC[0], "affected_api": ["evaluate"]}]  # a name this repository certainly contains
    assert any("references the affected API" in p for p in audit.evaluate(report(), exc, TODAY))


def test_live_exceptions_have_reasons_and_unused_apis():
    import json
    for e in json.loads((ROOT / "security" / "audit_exceptions.json").read_text())["exceptions"]:
        assert e["reason"] and e["review_by"] and e["affected_api"]
        assert audit.api_references(e["affected_api"]) == [], e["id"]
