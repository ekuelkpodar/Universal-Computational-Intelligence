"""Versioned local JSON Schema contracts (roadmap M7). ``contracts/v1/<name>.schema.json``.

``validate(name, obj)`` checks the schema and the semantic rules a schema cannot express. For event streams,
``ingest_time`` may not precede ``event_time``. For graph snapshots, edges may only reference listed nodes.
These contracts describe what UCIP itself produces and accepts. They do not claim compatibility with any
external system: that needs contract tests against that system's published schema.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema

ROOT = Path(__file__).parent
NAMES = ("graph-snapshot", "event-stream", "run-request", "result-summary", "evidence-bundle", "approval-decision")
VERSION = "v1"


class ContractError(ValueError):
    pass


@cache
def schema(name: str, version: str = VERSION) -> dict[str, Any]:
    if name not in NAMES:
        raise KeyError(name)
    return json.loads((ROOT / version / f"{name}.schema.json").read_text())


def _t(v):
    return v if isinstance(v, (int, float)) else __import__("datetime").datetime.fromisoformat(v).timestamp()


def validate(name: str, obj: Any, version: str = VERSION) -> None:
    s = schema(name, version)
    errors = sorted(jsonschema.Draft202012Validator(s, format_checker=jsonschema.FormatChecker()).iter_errors(obj),
                    key=lambda e: list(e.path))
    if errors:
        raise ContractError(f"{name}: " + "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
                                                    for e in errors[:5]))
    if name == "event-stream":
        for e in obj["events"]:
            if _t(e["ingest_time"]) < _t(e["event_time"]):
                raise ContractError(f"event-stream: {e['event_id']} ingested before it happened")
    if name == "graph-snapshot":
        ids = {n["id"] for n in obj["nodes"]}
        bad = [e for e in obj["edges"] if e["source"] not in ids or e["target"] not in ids]
        if bad:
            raise ContractError(f"graph-snapshot: {len(bad)} edges reference unlisted nodes")
