"""The platform scientific knowledge graph (RDF, rdflib).

Materialized from live platform state: engines, algorithms, domains, datasets, models, experiments,
hypotheses and evidence, plus workflow and job provenance links. Relationship types follow the UCIP
ontology (USES_ALGORITHM, ANALYZES_DATASET, SUPPORTS_HYPOTHESIS, CONTRADICTS_HYPOTHESIS, DERIVED_FROM,
VALIDATED_BY, APPLIES_TO_DOMAIN, DEPENDS_ON, HAS_ASSUMPTION, HAS_PARAMETER, HAS_LIMITATION,
GENERALIZES, IS_INSTANCE_OF, IMPLEMENTS_MODEL). Each statement derived from platform records carries
its record as source; nothing is inferred from text by an LLM. A Neo4j mirror is an optional adapter.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ucip.core.errors import InputValidationError

if TYPE_CHECKING:  # pragma: no cover
    from ucip.runtime.platform import Platform

NS = "https://applied-insight.org/ucip#"
FALLBACK_ONTOLOGY = f"""
@prefix ucip: <{NS}> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
ucip:Engine a owl:Class . ucip:Algorithm a owl:Class . ucip:Dataset a owl:Class . ucip:Model a owl:Class .
ucip:Hypothesis a owl:Class . ucip:Evidence a owl:Class . ucip:Experiment a owl:Class . ucip:Domain a owl:Class .
ucip:Concept a owl:Class . ucip:Equation a owl:Class .
"""
_FORBIDDEN_SPARQL = re.compile(r"\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|ADD|MOVE|COPY|SERVICE|WITH)\b", re.I)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", str(text))[:120]


Reader = Callable[[dict[str, Any]], bool]
"""Decides whether the caller may see a stored record (the API passes its ``can_read`` rule)."""

MAX_CACHED_READERS = 32


class PlatformKnowledgeGraph:
    """RDF view of the platform, filtered per reader.

    The engine/algorithm/domain catalog and the ontology are shared. User records (datasets, models,
    hypotheses and their evidence, experiments, research projects) appear only if the reader may read
    them, and a link is added only when its target is visible too, so identifiers of other users'
    records never appear. ``reader=None`` means unrestricted (local SDK use, where one user owns the store).
    """

    def __init__(self, platform: Platform) -> None:
        self.p = platform
        self._cache: OrderedDict[str, tuple[tuple, Any]] = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ build
    def _signature(self) -> tuple:
        """Changes whenever a record is added, edited (including sharing) or removed, or engines change."""
        s = self.p.store
        colls = (s.datasets, s.models, s.hypotheses, s.experiments, s.workflows, s.research_projects)
        return tuple((c.count(), c.last_updated()) for c in colls) + (len(self.p.registry.ids()),)

    def graph(self, reader: Reader | None = None, key: str = "*"):
        """The graph as seen by ``reader``. ``key`` identifies the reader for caching (for example role:name)."""
        if reader is not None and key == "*":
            raise ValueError("a filtered graph needs a cache key that identifies the reader")
        with self._lock:
            sig = self._signature()
            hit = self._cache.get(key)
            if hit and hit[0] == sig:
                self._cache.move_to_end(key)
                return hit[1]
            g = self._build(reader)
            self._cache[key] = (sig, g)
            self._cache.move_to_end(key)
            while len(self._cache) > MAX_CACHED_READERS:
                self._cache.popitem(last=False)
            return g

    def _ontology_ttl(self) -> tuple[str, str | None]:
        try:
            from ucip.engines import knowledge_graph as kgmod

            return getattr(kgmod, "UCIP_ONTOLOGY_TTL", FALLBACK_ONTOLOGY), getattr(kgmod, "UCIP_SHAPES_TTL", None)
        except Exception:
            return FALLBACK_ONTOLOGY, None

    def _build(self, reader: Reader | None = None):
        from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

        U = Namespace(NS)
        g = Graph()
        g.bind("ucip", U)
        onto, _ = self._ontology_ttl()
        try:
            g.parse(data=onto, format="turtle")
        except Exception:
            g.parse(data=FALLBACK_ONTOLOGY, format="turtle")

        def node(kind: str, ident: str, label: str) -> URIRef:
            n = U[f"{kind.lower()}/{_slug(ident)}"]
            g.add((n, RDF.type, U[kind]))
            g.add((n, RDFS.label, Literal(label)))
            return n

        domains: dict[str, URIRef] = {}

        def domain(d: str) -> URIRef:
            if d not in domains:
                domains[d] = node("Domain", d, d.replace("_", " ").title())
            return domains[d]

        engines = {}
        for md in self.p.registry.describe_all():
            e = node("Engine", md.id, md.name)
            engines[md.id] = e
            g.add((e, RDFS.comment, Literal(md.description)))
            g.add((e, U.status, Literal(md.status.value)))
            g.add((e, U.subsystem, Literal(md.subsystem)))
            for d in md.domains:
                g.add((e, U.APPLIES_TO_DOMAIN, domain(d)))
            for a in md.assumptions:
                g.add((e, U.HAS_ASSUMPTION, Literal(a)))
            for lim in md.limitations:
                g.add((e, U.HAS_LIMITATION, Literal(lim)))
            for pkg in md.primary_packages:
                g.add((e, U.DEPENDS_ON, node("Concept", f"pkg-{pkg}", f"package {pkg}")))
            for a in md.algorithms:
                an = node("Algorithm", f"{md.id}.{a.id}", a.name)
                g.add((e, U.USES_ALGORITHM, an))
                g.add((an, U.status, Literal(a.status.value)))
                g.add((an, U.available, Literal(a.available)))
                for c in a.capabilities:
                    g.add((an, U.capability, Literal(c)))
        for dm in self.p.domains.domains.values():
            dn = domain(dm.id)
            g.add((dn, RDFS.label, Literal(dm.name)))
            g.add((dn, RDFS.comment, Literal(dm.description)))
            for eid in dm.supported_engines:
                if eid in engines:
                    g.add((engines[eid], U.APPLIES_TO_DOMAIN, dn))
            for cls in dm.ontology.get("classes", []):
                name = cls["name"] if isinstance(cls, dict) else str(cls)
                c = node("Concept", f"{dm.id}-{name}", name)
                g.add((c, U.APPLIES_TO_DOMAIN, dn))
                parent = cls.get("subclass_of") if isinstance(cls, dict) else None
                if parent:
                    g.add((c, U.IS_INSTANCE_OF, node("Concept", f"{dm.id}-{parent}", parent)))
            for kr in dm.known_relationships:
                if "name" in kr:
                    eq = node("Equation", f"{dm.id}-{kr['name']}", kr["name"])
                    g.add((eq, U.APPLIES_TO_DOMAIN, dn))
                    if kr.get("expression"):
                        g.add((eq, U.expression, Literal(kr["expression"])))
        s = self.p.store

        def visible(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return docs if reader is None else [d for d in docs if reader(d)]

        datasets = visible(s.datasets.list(limit=1000))
        models = visible(s.models.list(limit=1000))
        hypotheses = visible(s.hypotheses.list(limit=1000))
        experiments = visible(s.experiments.list(limit=500))
        projects = visible(s.research_projects.list(limit=200))
        ds_ids = {d["id"] for d in datasets}
        model_ids = {m["id"] for m in models}
        hyp_ids = {h["id"] for h in hypotheses}
        for d in datasets:
            dn = node("Dataset", d["id"], d["name"])
            g.add((dn, U.modality, Literal(d.get("modality"))))
            g.add((dn, U.contentHash, Literal(d.get("content_hash"))))
            if d.get("domain"):
                g.add((dn, U.APPLIES_TO_DOMAIN, domain(d["domain"])))
            if d.get("parent_id") in ds_ids:
                g.add((dn, U.DERIVED_FROM, U[f"dataset/{_slug(d['parent_id'])}"]))
        for m in models:
            mn = node("Model", m["id"], f"{m['name']} v{m.get('version')}")
            g.add((mn, U.kind, Literal(m.get("kind"))))
            for k, v in (m.get("parameters") or {}).items():
                if isinstance(v, (int, float)):
                    g.add((mn, U.HAS_PARAMETER, Literal(f"{k}={v}")))
            if m.get("calibration_dataset") in ds_ids:
                g.add((mn, U.DERIVED_FROM, U[f"dataset/{_slug(m['calibration_dataset'])}"]))
            for a in m.get("assumptions", []):
                g.add((mn, U.HAS_ASSUMPTION, Literal(a)))
            for lim in m.get("limitations", []):
                g.add((mn, U.HAS_LIMITATION, Literal(lim)))
        for h in hypotheses:
            hn = node("Hypothesis", h["id"], h["statement"][:200])
            g.add((hn, U.status, Literal(h["status"])))
            g.add((hn, U.origin, Literal(h.get("origin", "algorithm"))))
            if h.get("domain"):
                g.add((hn, U.APPLIES_TO_DOMAIN, domain(h["domain"])))
            if h.get("mathematical_form"):
                eq = node("Equation", f"{h['id']}-form", h["mathematical_form"][:200])
                g.add((hn, U.IMPLEMENTS_MODEL, eq))
            for ds in (x for x in h.get("related_datasets", []) if x in ds_ids):
                g.add((hn, U.ANALYZES_DATASET, U[f"dataset/{_slug(ds)}"]))
            for mid in (x for x in h.get("related_models", []) if x in model_ids):
                g.add((hn, U.IMPLEMENTS_MODEL, U[f"model/{_slug(mid)}"]))
            for ev in h.get("evidence", []):
                en = node("Evidence", ev["id"], ev["description"][:200])
                g.add((en, U.quality, Literal(ev.get("quality"))))
                g.add((en, U.source, Literal(ev.get("source"))))
                rel = {"supporting": U.SUPPORTS_HYPOTHESIS, "contradicting": U.CONTRADICTS_HYPOTHESIS}.get(ev["kind"], U.relatesTo)
                g.add((en, rel, hn))
                if ev.get("execution_id"):
                    g.add((en, U.VALIDATED_BY, U[f"execution/{_slug(ev['execution_id'])}"]))
        for x in experiments:
            node("Experiment", x["id"], x["name"])
        for r in projects:
            rn = node("Experiment", r["id"], (r.get("question") or r["id"])[:200])
            g.add((rn, U.kind, Literal(r.get("kind"))))
            if r.get("dataset_id") in ds_ids:
                g.add((rn, U.ANALYZES_DATASET, U[f"dataset/{_slug(r['dataset_id'])}"]))
            for hid in (x for x in r.get("hypothesis_ids", []) if x in hyp_ids):
                g.add((rn, U.investigates, U[f"hypothesis/{_slug(hid)}"]))
        return g

    # ---------------------------------------------------------------- queries
    def sparql(self, query: str, limit: int = 500, reader: Reader | None = None, key: str = "*") -> dict[str, Any]:
        if len(query) > 20_000 or _FORBIDDEN_SPARQL.search(query):
            raise InputValidationError("only read-only SELECT/ASK/CONSTRUCT/DESCRIBE queries are allowed")
        res = self.graph(reader, key).query(query)
        if res.type == "ASK":
            return {"type": "ASK", "boolean": bool(res.askAnswer)}
        if res.type == "SELECT":
            vars_ = [str(v) for v in res.vars]
            rows = []
            for i, row in enumerate(res):
                if i >= limit:
                    break
                rows.append([None if v is None else str(v) for v in row])
            return {"type": "SELECT", "vars": vars_, "rows": rows, "truncated": len(rows) >= limit}
        triples = [[str(s), str(p), str(o)] for s, p, o in list(res.graph)[:limit]]
        return {"type": res.type, "triples": triples}

    def search(self, text: str, limit: int = 50, reader: Reader | None = None, key: str = "*") -> dict[str, Any]:
        from rdflib import RDF, RDFS

        g = self.graph(reader, key)
        q = text.lower()
        hits = []
        for s, _, o in g.triples((None, RDFS.label, None)):
            label = str(o)
            if q in label.lower() or q in str(s).lower():
                types = [str(t).split("#")[-1] for t in g.objects(s, RDF.type)]
                hits.append({"id": str(s), "label": label, "types": types, "score": 2 if label.lower().startswith(q) else 1})
        hits.sort(key=lambda h: (-h["score"], h["label"]))
        return {"results": hits[:limit]}

    def subgraph(self, focus: str | None = None, depth: int = 1, types: list[str] | None = None, limit: int = 800, reader: Reader | None = None, key: str = "*") -> dict[str, Any]:
        from rdflib import RDF, RDFS, Literal, URIRef

        g = self.graph(reader, key)
        label = {str(s): str(o) for s, _, o in g.triples((None, RDFS.label, None))}
        typ = {}
        for s, _, o in g.triples((None, RDF.type, None)):
            if str(o).startswith(NS):
                typ[str(s)] = str(o).split("#")[-1]
        edges = []
        for s, p, o in g:
            if isinstance(o, URIRef) and p != RDF.type and str(p).startswith(NS) and str(s) in typ and str(o) in typ:
                edges.append((str(s), str(p).split("#")[-1], str(o)))
        allowed = set(typ)
        if types:
            allowed = {n for n, t in typ.items() if t in types}
        if focus:
            frontier = {f for f in typ if f == focus or f.endswith("/" + _slug(focus))} or {
                n for n, lab in label.items() if focus.lower() in lab.lower() and n in typ}
            keep = set(frontier)
            for _ in range(depth):
                nxt = set()
                for s, _, o in edges:
                    if s in keep:
                        nxt.add(o)
                    if o in keep:
                        nxt.add(s)
                keep |= nxt
            allowed &= keep | frontier
        nodes = [{"id": n, "label": label.get(n, n.split("/")[-1]), "group": typ[n]} for n in typ if n in allowed][:limit]
        ids = {n["id"] for n in nodes}
        es = [{"source": s, "target": o, "label": p} for s, p, o in edges if s in ids and o in ids]
        details = {}
        for n in list(ids)[:200]:
            props = {}
            for _, p, o in g.triples((URIRef(n), None, None)):
                if isinstance(o, Literal) and str(p).startswith(NS):
                    props.setdefault(str(p).split("#")[-1], []).append(str(o))
            details[n] = props
        return {"nodes": nodes, "edges": es, "properties": details, "counts": {"triples": len(g), "nodes": len(typ)}}

    def ontology(self) -> dict[str, Any]:
        onto, shapes = self._ontology_ttl()
        from rdflib import OWL, RDF, RDFS, Graph

        og = Graph()
        og.parse(data=onto, format="turtle")
        classes = sorted({str(s).split("#")[-1] for s in og.subjects(RDF.type, OWL.Class)} |
                         {str(s).split("#")[-1] for s in og.subjects(RDF.type, RDFS.Class)})
        props = sorted({str(s).split("#")[-1] for s in og.subjects(RDF.type, OWL.ObjectProperty)} |
                       {str(s).split("#")[-1] for s in og.subjects(RDF.type, RDF.Property)})
        return {"namespace": NS, "classes": classes, "properties": props, "turtle": onto, "shapes": shapes}

    def validate(self, reader: Reader | None = None, key: str = "*") -> dict[str, Any]:
        _, shapes = self._ontology_ttl()
        if not shapes:
            return {"conforms": None, "message": "no SHACL shapes available"}
        try:
            from pyshacl import validate
        except ImportError:
            return {"conforms": None, "message": "pyshacl not installed"}
        from rdflib import Graph

        sg = Graph()
        sg.parse(data=shapes, format="turtle")
        conforms, _, text = validate(self.graph(reader, key), shacl_graph=sg, inference="none", allow_warnings=True)
        return {"conforms": bool(conforms), "report": text[:20_000]}
