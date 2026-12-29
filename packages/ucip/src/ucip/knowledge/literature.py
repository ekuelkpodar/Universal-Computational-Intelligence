"""Local literature retrieval over licensed fixtures, with passage-level grounding (roadmap M7).

* **Retrieval.** BM25 over passages of a local corpus; nothing is fetched. The bundled corpus
  (``examples/literature_fixtures/corpus.json``) is invented, CC0 and labelled as such.
* **Grounding.** Every returned item is one passage, cited with source id, version, publication date,
  correction status, section and character offsets, and the SHA-256 of the passage text.
* **Versions.** By default only the latest version of each source is searched; superseded versions stay
  queryable with ``all_versions=True``. Retracted versions are never used as support. Corrected versions
  are flagged.
* **Abstention.** Without a passage that scores at least ``min_score`` *and* contains at least 60 % of the
  query's content terms (after light suffix stripping),
  the answer is ``abstained`` with a reason. No passage is invented to fill the gap.
* **Contradictions.** These come from curated, structured claims in the corpus (subject, object,
  direction, optional condition), never from generated text. Two claims contradict when they share a subject
  and object, have different directions and both name the same condition (or none).
* **Separation.** The functions here are pure. They return new dicts and never write to the store, so
  they cannot change measured results, approvals or hypothesis status.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

FIXTURE = Path(__file__).resolve().parents[5] / "examples" / "literature_fixtures" / "corpus.json"
STOP = frozenset("a an and are as at be because by does do for from has have how in is it its of on or the this to "
                 "was were what when which why with all each only over".split())
K1, B = 1.5, 0.75


SUFFIXES = ("ations", "ation", "ated", "ates", "ate", "ions", "ion", "ing", "ed", "es", "s")
MIN_COVERAGE = 0.6


def _stem(t: str) -> str:
    for suf in SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            t = t[: -len(suf)]
            break
    return t[:-1] if t.endswith("e") and len(t) > 4 else t


def _tok(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def load(path: str | Path = FIXTURE) -> dict[str, Any]:
    corpus = json.loads(Path(path).read_text())
    if corpus.get("schema") != "ucip.literature-fixture/1" or not corpus.get("license"):
        raise ValueError("corpus must declare schema ucip.literature-fixture/1 and a license")
    return corpus


def _latest(src: dict[str, Any]) -> dict[str, Any]:
    return max(src["versions"], key=lambda v: v["published"])


def passages(corpus: dict[str, Any], *, all_versions: bool = False) -> list[dict[str, Any]]:
    out = []
    for src in corpus["sources"]:
        latest = _latest(src)
        for ver in src["versions"] if all_versions else [latest]:
            off = 0
            for i, p in enumerate(ver["passages"]):
                text = p["text"]
                out.append({"source_id": src["id"], "title": src["title"], "version": ver["version"],
                            "published": ver.get("published"), "correction_status": ver.get("correction_status", "unknown"),
                            "is_latest": ver is latest, "passage_index": i, "section": p.get("section"),
                            "locator": {"section": p.get("section"), "start": off, "end": off + len(text)},
                            "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()})
                off += len(text) + 1
    return out


def search(corpus: dict[str, Any], query: str, *, k: int = 5, all_versions: bool = False) -> list[dict[str, Any]]:
    docs = passages(corpus, all_versions=all_versions)
    toks = [_tok(d["text"]) for d in docs]
    avg = sum(map(len, toks)) / max(1, len(toks))
    df = Counter(t for ts in toks for t in set(ts))
    n = len(docs)
    q = _tok(query)
    scored = []
    for d, ts in zip(docs, toks, strict=True):
        tf = Counter(ts)
        s = 0.0
        for t in q:
            if tf[t]:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (K1 + 1) / (tf[t] + K1 * (1 - B + B * len(ts) / avg))
        if s > 0:
            scored.append({**d, "score": round(s, 4), "matched_terms": sorted(set(q) & set(ts))})
    scored.sort(key=lambda d: (-d["score"], d["source_id"], d["version"], d["passage_index"]))
    return scored[:k]


def _claims(corpus: dict[str, Any], *, all_versions: bool = False) -> list[dict[str, Any]]:
    out = []
    for src in corpus["sources"]:
        latest = _latest(src)
        for ver in src["versions"] if all_versions else [latest]:
            for c in ver.get("claims", []):
                p = ver["passages"][c["passage"]]
                out.append({**c, "source_id": src["id"], "version": ver["version"], "published": ver.get("published"),
                            "correction_status": ver.get("correction_status", "unknown"),
                            "passage_sha256": hashlib.sha256(p["text"].encode()).hexdigest()})
    return out


def contradictions(corpus: dict[str, Any], *, include_retracted: bool = False, all_versions: bool = False) -> list[dict[str, Any]]:
    """Current contradictions by default; ``all_versions=True`` also shows historical ones between superseded versions."""
    cs = [c for c in _claims(corpus, all_versions=all_versions) if include_retracted or c["correction_status"] != "retracted"]
    out = []
    for i, a in enumerate(cs):
        for b in cs[i + 1:]:
            if (a["subject"], a["object"]) == (b["subject"], b["object"]) and a["direction"] != b["direction"] \
                    and a.get("condition") == b.get("condition") and a["source_id"] != b["source_id"]:
                out.append({"subject": a["subject"], "object": a["object"], "claims": [a, b]})
    return out


def near_conflicts(corpus: dict[str, Any]) -> list[dict[str, Any]]:
    """Opposite directions where only the condition differs: these are not contradictions, but are reported so a reader sees them."""
    cs = [c for c in _claims(corpus) if c["correction_status"] != "retracted"]
    return [{"subject": a["subject"], "object": a["object"], "claims": [a, b]}
            for i, a in enumerate(cs) for b in cs[i + 1:]
            if (a["subject"], a["object"]) == (b["subject"], b["object"]) and a["direction"] != b["direction"]
            and a.get("condition") != b.get("condition") and a["source_id"] != b["source_id"]]


def cite(p: dict[str, Any]) -> str:
    flag = {"corrected": " [corrected]", "retracted": " [RETRACTED]", "unknown": " [correction status unknown]"}.get(
        p["correction_status"], "")
    return (f"{p['source_id']} v{p['version']} ({p.get('published') or 'date unknown'}){flag}, "
            f"{p['locator']['section']} [{p['locator']['start']}:{p['locator']['end']}]")


def answer(corpus: dict[str, Any], question: str, *, k: int = 3, min_score: float = 1.0) -> dict[str, Any]:
    """Return grounded passages for a question, or abstain. Retracted passages are listed separately and never support."""
    hits = search(corpus, question, k=k + 5)
    q = set(_tok(question))
    usable = [h for h in hits if h["correction_status"] != "retracted" and h["score"] >= min_score
              and len(h["matched_terms"]) >= MIN_COVERAGE * max(1, len(q))]
    retracted = [h for h in hits if h["correction_status"] == "retracted"]
    content = set(_tok(question))
    subj = [c for c in contradictions(corpus)
            if content & set(_tok(c["subject"])) and content & set(_tok(c["object"]))]
    base = {"question": question, "retracted_matches": [{"citation": cite(h), "sha256": h["sha256"]} for h in retracted],
            "contradictions": subj, "near_conflicts": [c for c in near_conflicts(corpus)
                                                       if content & set(_tok(c["subject"]))],
            "grounding": "passage", "generated_text": None}
    if not usable:
        return {**base, "status": "abstained", "reason": "no non-retracted passage matches the question above the "
                                                         f"score threshold {min_score} and covers "
                                                         f"{MIN_COVERAGE:.0%} of its terms", "passages": []}
    return {**base, "status": "contested" if subj else "grounded",
            "passages": [{"citation": cite(h), "text": h["text"], "sha256": h["sha256"], "score": h["score"],
                          "source_id": h["source_id"], "version": h["version"], "published": h["published"],
                          "correction_status": h["correction_status"], "locator": h["locator"]} for h in usable[:k]]}
