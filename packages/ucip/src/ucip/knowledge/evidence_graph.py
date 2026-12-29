"""A scientific evidence graph: literature, UCIP results and approvals in one RDF graph (roadmap M7).

The graph uses the UCIP ontology 0.2.0 classes: Source, SourceVersion, Passage, Claim, Variable,
Dataset, Observation, Experiment, Intervention and ApprovalRecord. It supports:

* **versioned citations:** each claim cites the exact source version, with date and correction status;
* **contradiction queries:** ``contradictions(g)`` asks SPARQL for symmetric ``ucip:CONTRADICTS`` links;
* **claim-to-input traversal:** ``claim_inputs(g, claim)`` follows
  ``(USED_INPUT|GROUNDED_IN|IN_VERSION)+`` back to passages, versions, jobs and datasets.

The graph is a read model built from stored records. Building it never writes to the store, and
no literature claim can change a measured result, an approval or a hypothesis status.
"""

from __future__ import annotations

import re
from typing import Any

from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import XSD

from ucip.engines.knowledge_graph import UCIP_NS, UCIP_ONTOLOGY_TTL
from ucip.knowledge import literature as LIT

U = Namespace(UCIP_NS)
D = Namespace("https://applied-insight.org/ucip/evidence/")


PFX = f"PREFIX ucip: <{UCIP_NS}>\n"


def _id(*parts: str) -> URIRef:
    return D["/".join(re.sub(r"[^A-Za-z0-9_.-]+", "_", str(p)) for p in parts)]


def build(corpus: dict[str, Any] | None = None, *, investigations: list[dict[str, Any]] = (),
          approvals: list[dict[str, Any]] = (), with_ontology: bool = True) -> Graph:
    g = Graph()
    g.bind("ucip", U)
    g.bind("ev", D)
    if with_ontology:
        g.parse(data=UCIP_ONTOLOGY_TTL, format="turtle")

    def variable(name: str) -> URIRef:
        v = _id("variable", name)
        g.add((v, RDF.type, U.Variable))
        g.add((v, RDFS.label, Literal(name)))
        return v

    claim_nodes: dict[tuple, URIRef] = {}
    for src in (corpus or {}).get("sources", []):
        s = _id("source", src["id"])
        g.add((s, RDF.type, U.Source))
        g.add((s, RDFS.label, Literal(src["title"])))
        for ver in src["versions"]:
            v = _id("source", src["id"], "v" + ver["version"])
            g.add((v, RDF.type, U.SourceVersion))
            g.add((s, U.HAS_VERSION, v))
            g.add((v, U.versionLabel, Literal(ver["version"])))
            g.add((v, U.correctionStatus, Literal(ver.get("correction_status", "unknown"))))
            if ver.get("published"):
                g.add((v, U.published, Literal(ver["published"], datatype=XSD.date)))
            if ver.get("supersedes"):
                g.add((v, U.SUPERSEDES, _id("source", src["id"], "v" + ver["supersedes"])))
            off = 0
            pnodes = []
            for i, p in enumerate(ver["passages"]):
                pn = _id("source", src["id"], "v" + ver["version"], f"p{i}")
                g.add((pn, RDF.type, U.Passage))
                g.add((pn, U.IN_VERSION, v))
                g.add((pn, U.text, Literal(p["text"])))
                g.add((pn, U.locator, Literal(f"{p.get('section')}[{off}:{off + len(p['text'])}]")))
                off += len(p["text"]) + 1
                pnodes.append(pn)
            for j, c in enumerate(ver.get("claims", [])):
                cn = _id("claim", src["id"], "v" + ver["version"], str(j))
                g.add((cn, RDF.type, U.Claim))
                g.add((cn, U.text, Literal(f"{c['subject']} {c['direction']} {c['object']}"
                                           + (f" ({c['condition']})" if c.get("condition") else ""))))
                g.add((cn, U.GROUNDED_IN, pnodes[c["passage"]]))
                g.add((cn, U.ABOUT, variable(c["subject"])))
                g.add((cn, U.ABOUT, variable(c["object"])))
                claim_nodes[(src["id"], ver["version"], j)] = cn
    if corpus:
        for con in LIT.contradictions(corpus, all_versions=True):
            a, b = con["claims"]
            na = next(n for (sid, ver, _), n in claim_nodes.items() if (sid, ver) == (a["source_id"], a["version"]))
            nb = next(n for (sid, ver, _), n in claim_nodes.items() if (sid, ver) == (b["source_id"], b["version"]))
            g.add((na, U.CONTRADICTS, nb))
            g.add((nb, U.CONTRADICTS, na))

    for inv in investigations:
        iv = _id("investigation", inv["id"])
        g.add((iv, RDF.type, U.Experiment))
        g.add((iv, RDFS.label, Literal(inv.get("question", inv["id"]))))
        if inv.get("dataset_id"):
            ds = _id("dataset", inv["dataset_id"])
            g.add((ds, RDF.type, U.Dataset))
            g.add((iv, U.USED_INPUT, ds))
            ho = inv.get("holdout") or {}
            if ho.get("variables"):
                ob = _id("observation", inv["id"], "holdout")
                g.add((ob, RDF.type, U.Observation))
                g.add((ob, U.IN_DATASET, ds))
                g.add((iv, U.USED_INPUT, ob))
                for var in ho["variables"]:
                    g.add((ob, U.OBSERVES, variable(var)))
        for j in inv.get("jobs") or []:
            jn = _id("job", j)
            g.add((iv, U.USED_INPUT, jn))
        for c in inv.get("candidates") or []:
            if c.get("status") != "provisionally_supported":
                continue
            cn = _id("claim", inv["id"], c["name"])
            g.add((cn, RDF.type, U.Claim))
            g.add((cn, U.text, Literal(f"{c['name']}: {c.get('equations') or c.get('equation')}")))
            g.add((cn, U.USED_INPUT, iv))
            g.add((cn, U.status, Literal(c["status"])))
    for a in approvals:
        an = _id("approval", a["decision_id"])
        g.add((an, RDF.type, U.ApprovalRecord))
        g.add((an, U.decision, Literal(a["decision"])))
        g.add((an, U.APPROVES, _id("request", a["request_digest"])))
        g.add((an, U.source, Literal(a["approver"]["authority"])))
    return g


def contradictions(g: Graph) -> list[dict[str, str]]:
    q = PFX + """
    SELECT ?a ?ta ?b ?tb WHERE { ?a ucip:CONTRADICTS ?b . ?a ucip:text ?ta . ?b ucip:text ?tb .
                                 FILTER(STR(?a) < STR(?b)) } ORDER BY ?a ?b"""
    return [{"a": str(r.a), "a_text": str(r.ta), "b": str(r.b), "b_text": str(r.tb)} for r in g.query(q)]


def claim_inputs(g: Graph, claim: str | URIRef) -> list[dict[str, str]]:
    q = PFX + """ PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT DISTINCT ?n ?type WHERE { ?c (ucip:USED_INPUT|ucip:GROUNDED_IN|ucip:IN_VERSION|ucip:IN_DATASET)+ ?n .
                                     OPTIONAL { ?n rdf:type ?type } } ORDER BY ?n"""
    return [{"node": str(r.n), "type": str(r.type).split("#")[-1] if r.type else None}
            for r in g.query(q, initBindings={"c": URIRef(str(claim))})]


def citation(g: Graph, claim: str | URIRef) -> list[dict[str, str]]:
    q = PFX + """
    SELECT ?p ?v ?label ?date ?status ?loc WHERE { ?c ucip:GROUNDED_IN ?p . ?p ucip:IN_VERSION ?v ; ucip:locator ?loc .
        ?v ucip:versionLabel ?label ; ucip:correctionStatus ?status . OPTIONAL { ?v ucip:published ?date } }"""
    return [{"passage": str(r.p), "version": str(r.label), "published": str(r.date) if r.date else None,
             "correction_status": str(r.status), "locator": str(r.loc)}
            for r in g.query(q, initBindings={"c": URIRef(str(claim))})]
