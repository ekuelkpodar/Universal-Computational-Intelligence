"""Engine 18 — Knowledge Graph Engine: RDF graphs, SPARQL, RDFS/OWL-RL inference, SHACL, property graphs,
entity resolution, heuristic extraction, TransE link prediction, semantic search and graph retrieval."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.safexml import check_xml
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate

UCIP_NS = "https://applied-insight.org/ucip#"
DATA_NS = "https://applied-insight.org/ucip/data#"
MAX_TEXT = 2_000_000
MAX_TRIPLES = 50_000
MAX_INFERENCE_TRIPLES = 20_000

def _ontology_versions(g, out: Out) -> list[dict[str, Any]]:
    """OWL 2 ontology header per owl:Ontology: IRI, versionIRI, versionInfo, priorVersion and compatibility links,
    with the structural rules of OWL 2 (section 3.1) and their common misuses checked."""
    import re

    from rdflib import OWL, RDF, URIRef

    res = []
    for ont in sorted(set(g.subjects(RDF.type, OWL.Ontology)), key=str):
        vi = sorted(str(v) for v in g.objects(ont, OWL.versionIRI))
        info = sorted(str(v) for v in g.objects(ont, OWL.versionInfo))
        prior = sorted(str(v) for v in g.objects(ont, OWL.priorVersion))
        d = {"iri": str(ont) if isinstance(ont, URIRef) else None, "version_iri": vi[0] if len(vi) == 1 else vi or None,
             "version_info": info, "prior_version": prior,
             "backward_compatible_with": sorted(str(v) for v in g.objects(ont, OWL.backwardCompatibleWith)),
             "incompatible_with": sorted(str(v) for v in g.objects(ont, OWL.incompatibleWith)),
             "imports": sorted(str(v) for v in g.objects(ont, OWL.imports))}
        name = d["iri"] or "anonymous ontology"
        problems = []
        if d["iri"] is None and vi:
            problems.append("an ontology without an IRI cannot have a version IRI (OWL 2, section 3.1)")
        if len(vi) > 1:
            problems.append(f"{len(vi)} version IRIs; OWL 2 allows at most one")
        own = set(vi) | ({d["iri"]} if d["iri"] else set())
        for rel in ("prior_version", "backward_compatible_with", "incompatible_with"):
            if own & set(d[rel]):
                problems.append(f"{rel.replace('_', ' ')} points to this ontology itself")
        if set(d["backward_compatible_with"]) & set(d["incompatible_with"]):
            problems.append("a version is declared both backward compatible and incompatible")
        if len(vi) == 1 and info:  # a version number spelled in the IRI must match versionInfo
            nums = re.findall(r"\d+(?:\.\d+)+", vi[0])
            if nums and not any(nums[-1] == i or i.endswith(nums[-1]) for i in info):
                problems.append(f"version IRI says {nums[-1]} but owl:versionInfo says {', '.join(info)}")
        d["problems"] = problems
        out.check(f"ontology_header:{name}", not problems, problems or None, severity="warning")
        if not vi and d["iri"]:
            out.warnings.append(f"{name} declares no owl:versionIRI: imports of it cannot pin a version.")
        res.append(d)
    return res


UCIP_ONTOLOGY_TTL = """\
@prefix ucip: <https://applied-insight.org/ucip#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

<https://applied-insight.org/ucip> a owl:Ontology ;
    rdfs:label "UCIP scientific ontology" ;
    owl:versionIRI <https://applied-insight.org/ucip/0.2.0> ;
    owl:versionInfo "0.2.0" .

ucip:Concept    a owl:Class ; rdfs:label "Concept" ; rdfs:comment "A scientific concept or construct." .
ucip:Equation   a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Equation" ; rdfs:comment "A mathematical relation." .
ucip:Algorithm  a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Algorithm" ; rdfs:comment "A computational procedure." .
ucip:Model      a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Model" ; rdfs:comment "A scientific or computational model." .
ucip:Hypothesis a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Hypothesis" ; rdfs:comment "A falsifiable scientific claim." .
ucip:Domain     a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Domain" ; rdfs:comment "A field of application." .
ucip:Engine     a owl:Class ; rdfs:label "Engine" ; rdfs:comment "A UCIP computational engine." .
ucip:Dataset    a owl:Class ; rdfs:label "Dataset" ; rdfs:comment "A collection of data." .
ucip:Experiment a owl:Class ; rdfs:label "Experiment" ; rdfs:comment "A designed computational or empirical experiment." .
ucip:Evidence   a owl:Class ; rdfs:label "Evidence" ; rdfs:comment "A result bearing on a hypothesis." .

ucip:USES_ALGORITHM a owl:ObjectProperty ; rdfs:label "uses algorithm" ; rdfs:range ucip:Algorithm .
ucip:IMPLEMENTS_MODEL a owl:ObjectProperty ; rdfs:label "implements model" ; rdfs:range ucip:Model .
ucip:ANALYZES_DATASET a owl:ObjectProperty ; rdfs:label "analyzes dataset" ; rdfs:range ucip:Dataset .
ucip:SUPPORTS_HYPOTHESIS a owl:ObjectProperty ; rdfs:label "supports hypothesis" ; rdfs:domain ucip:Evidence ; rdfs:range ucip:Hypothesis .
ucip:CONTRADICTS_HYPOTHESIS a owl:ObjectProperty ; rdfs:label "contradicts hypothesis" ; rdfs:domain ucip:Evidence ; rdfs:range ucip:Hypothesis .
ucip:DERIVED_FROM a owl:ObjectProperty , owl:TransitiveProperty ; rdfs:label "derived from" .
ucip:VALIDATED_BY a owl:ObjectProperty ; rdfs:label "validated by" .
ucip:APPLIES_TO_DOMAIN a owl:ObjectProperty ; rdfs:label "applies to domain" ; rdfs:range ucip:Domain .
ucip:DEPENDS_ON a owl:ObjectProperty , owl:TransitiveProperty ; rdfs:label "depends on" .
ucip:HAS_ASSUMPTION a owl:ObjectProperty ; rdfs:label "has assumption" .
ucip:HAS_PARAMETER a owl:ObjectProperty ; rdfs:label "has parameter" .
ucip:HAS_LIMITATION a owl:ObjectProperty ; rdfs:label "has limitation" .
ucip:GENERALIZES a owl:ObjectProperty , owl:TransitiveProperty ; rdfs:label "generalizes" .
ucip:IS_INSTANCE_OF a owl:ObjectProperty ; rdfs:label "is instance of" .

# --- scientific evidence extension (0.2.0)
ucip:Theory        a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Theory" ; rdfs:comment "A body of explanation that equations and claims belong to." .
ucip:Variable      a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Variable" ; rdfs:comment "A measured or latent quantity, with units where known." .
ucip:Constraint    a owl:Class ; rdfs:subClassOf ucip:Concept ; rdfs:label "Constraint" ; rdfs:comment "A conservation law, bound or admissibility condition." .
ucip:Observation   a owl:Class ; rdfs:label "Observation" ; rdfs:comment "A recorded measurement from a dataset." .
ucip:Claim         a owl:Class ; rdfs:label "Claim" ; rdfs:comment "A statement asserted by a source or by a UCIP result. A claim is never a measurement." .
ucip:Intervention  a owl:Class ; rdfs:label "Intervention" ; rdfs:comment "A deliberate change applied in an experiment or proposed as an action." .
ucip:ApprovalRecord a owl:Class ; rdfs:label "Approval record" ; rdfs:comment "A decision by an accountable approver; generated text cannot create one." .
ucip:Source        a owl:Class ; rdfs:label "Source" ; rdfs:comment "A cited document; each version is a separate SourceVersion." .
ucip:SourceVersion a owl:Class ; rdfs:label "Source version" ; rdfs:comment "One dated version of a source, with its correction status." .
ucip:Passage       a owl:Class ; rdfs:label "Passage" ; rdfs:comment "A located span of a source version that grounds a claim." .

ucip:HAS_VERSION a owl:ObjectProperty ; rdfs:label "has version" ; rdfs:domain ucip:Source ; rdfs:range ucip:SourceVersion .
ucip:SUPERSEDES a owl:ObjectProperty ; rdfs:label "supersedes" ; rdfs:domain ucip:SourceVersion ; rdfs:range ucip:SourceVersion .
ucip:IN_VERSION a owl:ObjectProperty ; rdfs:label "in version" ; rdfs:domain ucip:Passage ; rdfs:range ucip:SourceVersion .
ucip:GROUNDED_IN a owl:ObjectProperty ; rdfs:label "grounded in" ; rdfs:domain ucip:Claim ; rdfs:range ucip:Passage .
ucip:CONTRADICTS a owl:ObjectProperty , owl:SymmetricProperty ; rdfs:label "contradicts" ; rdfs:domain ucip:Claim ; rdfs:range ucip:Claim .
ucip:ABOUT a owl:ObjectProperty ; rdfs:label "about" ; rdfs:domain ucip:Claim .
ucip:PART_OF_THEORY a owl:ObjectProperty ; rdfs:label "part of theory" ; rdfs:range ucip:Theory .
ucip:RELATES_VARIABLE a owl:ObjectProperty ; rdfs:label "relates variable" ; rdfs:domain ucip:Equation ; rdfs:range ucip:Variable .
ucip:CONSTRAINED_BY a owl:ObjectProperty ; rdfs:label "constrained by" ; rdfs:range ucip:Constraint .
ucip:OBSERVES a owl:ObjectProperty ; rdfs:label "observes" ; rdfs:domain ucip:Observation ; rdfs:range ucip:Variable .
ucip:IN_DATASET a owl:ObjectProperty ; rdfs:label "in dataset" ; rdfs:domain ucip:Observation ; rdfs:range ucip:Dataset .
ucip:TESTS a owl:ObjectProperty ; rdfs:label "tests" ; rdfs:domain ucip:Experiment .
ucip:APPLIES_INTERVENTION a owl:ObjectProperty ; rdfs:label "applies intervention" ; rdfs:domain ucip:Experiment ; rdfs:range ucip:Intervention .
ucip:USED_INPUT a owl:ObjectProperty ; rdfs:label "used input" ; rdfs:comment "a result or claim used this dataset, observation, job or claim" .
ucip:APPROVES a owl:ObjectProperty ; rdfs:label "approves" ; rdfs:domain ucip:ApprovalRecord .

ucip:published a owl:DatatypeProperty ; rdfs:label "published (date)" ; rdfs:domain ucip:SourceVersion ; rdfs:range xsd:date .
ucip:versionLabel a owl:DatatypeProperty ; rdfs:label "version label" ; rdfs:domain ucip:SourceVersion .
ucip:correctionStatus a owl:DatatypeProperty ; rdfs:label "correction status" ; rdfs:domain ucip:SourceVersion ; rdfs:comment "none | corrected | retracted | unknown" .
ucip:locator a owl:DatatypeProperty ; rdfs:label "locator" ; rdfs:domain ucip:Passage ; rdfs:comment "section and character offsets within the version" .
ucip:text a owl:DatatypeProperty ; rdfs:label "text" .
ucip:units a owl:DatatypeProperty ; rdfs:label "units" ; rdfs:domain ucip:Variable .
ucip:decision a owl:DatatypeProperty ; rdfs:label "decision" ; rdfs:domain ucip:ApprovalRecord .

ucip:status a owl:DatatypeProperty ; rdfs:label "status" ; rdfs:domain ucip:Hypothesis ; rdfs:range xsd:string .
ucip:confidence a owl:DatatypeProperty ; rdfs:label "confidence" ; rdfs:range xsd:decimal .
ucip:source a owl:DatatypeProperty ; rdfs:label "source" .
"""

UCIP_SHAPES_TTL = """\
@prefix ucip: <https://applied-insight.org/ucip#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

ucip:HypothesisShape a sh:NodeShape ;
    sh:targetClass ucip:Hypothesis ;
    sh:property [
        sh:path ucip:status ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:nodeKind sh:Literal ;
        sh:in ( "proposed" "untested" "under_investigation" "provisionally_supported" "contradicted"
                "inconclusive" "independently_replicated" ) ;
        sh:message "Every Hypothesis needs exactly one status from the allowed set." ;
    ] .

ucip:ClaimShape a sh:NodeShape ;
    sh:targetClass ucip:Claim ;
    sh:property [ sh:path ucip:text ; sh:minCount 1 ; sh:maxCount 1 ; sh:message "A claim states exactly one text." ] ;
    sh:or ( [ sh:path ucip:GROUNDED_IN ; sh:minCount 1 ] [ sh:path ucip:USED_INPUT ; sh:minCount 1 ] ) ;
    sh:message "A claim must be grounded in a passage or derived from recorded inputs." .

ucip:SourceVersionShape a sh:NodeShape ;
    sh:targetClass ucip:SourceVersion ;
    sh:property [ sh:path ucip:versionLabel ; sh:minCount 1 ; sh:maxCount 1 ] ;
    sh:property [ sh:path ucip:correctionStatus ; sh:minCount 1 ; sh:maxCount 1 ;
                  sh:in ( "none" "corrected" "retracted" "unknown" ) ] .

ucip:ApprovalRecordShape a sh:NodeShape ;
    sh:targetClass ucip:ApprovalRecord ;
    sh:property [ sh:path ucip:decision ; sh:minCount 1 ; sh:maxCount 1 ; sh:in ( "approve" "deny" ) ] ;
    sh:property [ sh:path ucip:APPROVES ; sh:minCount 1 ] .

ucip:EvidenceShape a sh:NodeShape ;
    sh:targetClass ucip:Evidence ;
    sh:or (
        [ sh:path ucip:SUPPORTS_HYPOTHESIS ; sh:minCount 1 ]
        [ sh:path ucip:CONTRADICTS_HYPOTHESIS ; sh:minCount 1 ]
    ) ;
    sh:message "Evidence must link to at least one hypothesis (supports or contradicts)." ;
    sh:property [
        sh:path ucip:confidence ;
        sh:maxCount 1 ;
        sh:datatype xsd:decimal ;
        sh:minInclusive 0 ;
        sh:maxInclusive 1 ;
    ] .
"""

_STD_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "prov": "http://www.w3.org/ns/prov#",
    "sh": "http://www.w3.org/ns/shacl#",
    "ucip": UCIP_NS,
    "ex": DATA_NS,
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "schema": "https://schema.org/",
}
_IRI_BAD = re.compile(r'[\s<>"{}|\\^`]')
_FORBIDDEN_SPARQL = re.compile(r"\b(INSERT|DELETE|LOAD|CLEAR|CREATE|DROP|COPY|MOVE|ADD|SERVICE|FROM|WITH|USING)\b", re.I)


# ----------------------------------------------------------------------------- input models
class Triple(Spec):
    s: str = Field(..., max_length=2000)
    p: str = Field(..., max_length=2000)
    o: str | float | int | bool = Field(..., description="object IRI/CURIE/name, or literal value")
    literal: bool | None = Field(None, description="force literal (True) or resource (False); default: numbers/bools literal")
    datatype: str | None = None
    lang: str | None = Field(None, max_length=20)
    source: str | None = Field(None, max_length=2000, description="provenance source (used by reification)")
    confidence: float | None = Field(None, ge=0, le=1)


class GraphSource(Inputs):
    triples: list[Triple] = Field([], max_length=MAX_TRIPLES)
    rdf_text: str | None = Field(None, max_length=MAX_TEXT, description="Turtle / N-Triples / JSON-LD / RDF-XML text, "
                                                                     "or TriG / N-Quads with named graphs")
    rdf_format: Literal["turtle", "nt", "json-ld", "xml", "trig", "nquads"] = Field(
        "turtle", description="trig and nquads keep named graphs; only build_graph and sparql_query accept them")
    prefixes: dict[str, str] = Field({}, description="extra prefix -> namespace IRI used to expand CURIEs in triples")
    include_ucip_ontology: bool = False


class BuildInputs(GraphSource):
    reify_provenance: bool = Field(False, description="reify triples that carry source/confidence (rdf:Statement)")
    serialize_format: Literal["turtle", "nt", "json-ld", "trig", "nquads"] = Field(
        "turtle", description="trig or nquads is required when the input has named graphs")
    max_serialized_chars: int = Field(200_000, ge=1000, le=2_000_000)


class SparqlInputs(GraphSource):
    query: str = Field(..., max_length=20_000)
    inference: Literal["none", "rdfs", "owlrl", "rdfs_owlrl"] = "none"
    limit: int = Field(1000, ge=1, le=50_000)


class InferInputs(GraphSource):
    semantics: Literal["rdfs", "owlrl", "rdfs_owlrl"] = "rdfs"
    sample: int = Field(50, ge=0, le=5000)


class ShaclInputs(GraphSource):
    shapes_text: str | None = Field(None, max_length=MAX_TEXT, description="SHACL shapes (Turtle); default UCIP_SHAPES_TTL")
    inference: Literal["none", "rdfs", "owlrl", "both"] = "rdfs"
    max_results: int = Field(500, ge=1, le=10_000)


class OntologyInputs(GraphSource):
    use_ucip_ontology_if_empty: bool = True


class PGNode(Spec):
    id: str = Field(..., max_length=500)
    labels: list[str] = []
    properties: dict[str, Any] = {}


class PGEdge(Spec):
    source: str
    target: str
    type: str = "RELATED_TO"
    properties: dict[str, Any] = {}


class PGFilter(Spec):
    var: str
    property: str
    op: Literal["=", "!=", "<", "<=", ">", ">=", "contains", "in"] = "="
    value: Any


class PropertyGraphInputs(Inputs):
    nodes: list[PGNode] = Field(..., max_length=50_000)
    edges: list[PGEdge] = Field([], max_length=200_000)
    pattern: str = Field(..., max_length=500, description="e.g. (a:Person {name: 'Ada'})-[:WORKS_ON]->(p:Project)")
    where: list[PGFilter] = Field([], max_length=20)
    limit: int = Field(1000, ge=1, le=10_000)


class Record(Spec):
    id: str
    name: str = Field(..., max_length=500)
    attributes: dict[str, Any] = {}


class EntityResolutionInputs(Inputs):
    records: list[Record] = Field(..., min_length=2, max_length=20_000)
    similarity: Literal["jaro_winkler", "levenshtein"] = "jaro_winkler"
    threshold: float = Field(0.9, gt=0, le=1)
    blocking: Literal["prefix", "token", "none"] = "token"
    prefix_length: int = Field(3, ge=1, le=20)
    attribute_weights: dict[str, float] = Field({}, description="exact-match bonus weights for attributes (added to similarity, capped at 1)")
    ground_truth: dict[str, str] | None = Field(None, description="record id -> true cluster id; enables precision/recall")


class RelationTrigger(Spec):
    predicate: str
    triggers: list[str] = Field(..., min_length=1, max_length=50)
    subject_types: list[str] | None = None
    object_types: list[str] | None = None


class ExtractionInputs(Inputs):
    text: str = Field(..., max_length=200_000)
    dictionary: dict[str, str] = Field({}, description="surface form -> entity type (case-insensitive whole-word match)")
    relations: list[RelationTrigger] = Field([], max_length=100)
    capitalized_phrases: bool = Field(True, description="also tag capitalized multi-word phrases as candidate entities")


class EmbeddingInputs(Inputs):
    triples: list[tuple[str, str, str]] = Field(..., min_length=10, max_length=100_000)
    test_triples: list[tuple[str, str, str]] | None = Field(None, description="held-out triples; default random split")
    test_fraction: float = Field(0.1, gt=0, lt=0.5)
    dim: int = Field(32, ge=2, le=256)
    epochs: int = Field(200, ge=1, le=5000)
    learning_rate: float = Field(0.05, gt=0, le=1)
    margin: float = Field(1.0, gt=0)
    batch_size: int = Field(128, ge=1, le=10_000)
    norm: Literal[1, 2] = 1
    hits_at: list[int] = [1, 3, 10]
    predict: list[tuple[str, str]] = Field([], max_length=100, description="(head, relation) queries for tail prediction")
    top_k: int = Field(5, ge=1, le=100)


class Document(Spec):
    id: str
    label: str = ""
    description: str = ""


class SearchInputs(GraphSource):
    query: str = Field(..., min_length=1, max_length=2000)
    documents: list[Document] = Field([], max_length=100_000, description="explicit corpus; else built from graph labels/comments")
    top_k: int = Field(10, ge=1, le=1000)
    ngram_max: int = Field(2, ge=1, le=3)
    analyzer: Literal["word", "char_wb"] = "word"


class RetrievalInputs(GraphSource):
    query: str = Field(..., min_length=1, max_length=2000)
    seeds: int = Field(3, ge=1, le=50, description="number of top-matched seed entities")
    hops: int = Field(1, ge=0, le=4)
    max_triples: int = Field(200, ge=1, le=5000)
    min_score: float = Field(0.0, ge=0, le=1)


class ReifyInputs(Inputs):
    statements: list[Triple] = Field(..., min_length=1, max_length=MAX_TRIPLES)
    prefixes: dict[str, str] = {}
    min_confidence: float = Field(0.0, ge=0, le=1)
    combine: Literal["noisy_or", "max", "mean"] = "noisy_or"


# ----------------------------------------------------------------------------- RDF helpers
def _check_jsonld(text: str) -> None:
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputValidationError(f"invalid JSON-LD: {exc}") from None

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "@context":
                    ctxs = v if isinstance(v, list) else [v]
                    for c in ctxs:
                        if isinstance(c, str):
                            raise InputValidationError("remote JSON-LD @context references are not allowed; inline the context")
                        if isinstance(c, dict) and "@import" in c:
                            raise InputValidationError("JSON-LD @import is not allowed")
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(doc)


def _expand(term: str, prefixes: dict[str, str]):
    from rdflib import RDF, URIRef

    t = term.strip()
    if t == "a":
        return RDF.type
    if t.startswith("<") and t.endswith(">"):
        t = t[1:-1]
    if "://" in t or t.startswith("urn:"):
        iri = t
    elif ":" in t:
        pre, local = t.split(":", 1)
        if pre not in prefixes:
            raise InputValidationError(f"unknown prefix '{pre}' in '{term}'")
        iri = prefixes[pre] + local
    else:
        iri = DATA_NS + re.sub(r"\s+", "_", t)
    if _IRI_BAD.search(iri) or not iri:
        raise InputValidationError(f"invalid IRI: {term!r}")
    return URIRef(iri)


def _object(tr: Triple, prefixes: dict[str, str]):
    from rdflib import Literal as Lit

    o = tr.o
    is_lit = tr.literal if tr.literal is not None else (not isinstance(o, str) or bool(tr.lang) or bool(tr.datatype))
    if not is_lit:
        return _expand(str(o), prefixes)
    if tr.lang:
        return Lit(str(o), lang=tr.lang)
    if tr.datatype:
        return Lit(o, datatype=_expand(tr.datatype, prefixes))
    return Lit(o)


def _new_graph():
    from rdflib import Graph, Namespace

    g = Graph()
    for k, v in _STD_PREFIXES.items():
        g.bind(k, Namespace(v), override=True)
    return g


QUAD_FORMATS = ("trig", "nquads")


def _build_dataset(p: GraphSource) -> tuple[Any, dict[str, str]]:
    """An rdflib Dataset that keeps named graphs (TriG / N-Quads). JSON triples go to the default graph. SPARQL over
    it uses the standard dataset semantics: the default graph is the unnamed graph; GRAPH reaches the named ones."""
    from rdflib import Dataset, Namespace

    prefixes = {**_STD_PREFIXES, **p.prefixes}
    ds = Dataset(default_union=False)
    for k, v in _STD_PREFIXES.items():
        ds.bind(k, Namespace(v), override=True)
    if p.include_ucip_ontology:
        ds.default_context.parse(data=UCIP_ONTOLOGY_TTL, format="turtle")
    if p.rdf_text:
        try:
            ds.parse(data=p.rdf_text, format=p.rdf_format, publicID="urn:ucip:input/")
        except Exception as exc:
            raise InputValidationError(f"could not parse {p.rdf_format}: {type(exc).__name__}: {exc}") from None
    for tr in p.triples:
        ds.default_context.add((_expand(tr.s, prefixes), _expand(tr.p, prefixes), _object(tr, prefixes)))
    n = sum(1 for _ in ds.quads((None, None, None, None)))
    if n > MAX_TRIPLES * 2:
        raise InputValidationError(f"dataset has {n} quads (> {MAX_TRIPLES * 2})")
    for k, v in p.prefixes.items():
        ds.bind(k, v, override=True)
    return ds, prefixes


def _build(p: GraphSource) -> tuple[Any, dict[str, str]]:
    if p.rdf_format in QUAD_FORMATS:
        raise InputValidationError(f"rdf_format '{p.rdf_format}' holds named graphs; only build_graph and sparql_query "
                                   "accept it (this algorithm works on one graph and would merge them)")
    prefixes = {**_STD_PREFIXES, **p.prefixes}
    g = _new_graph()
    if p.include_ucip_ontology:
        g.parse(data=UCIP_ONTOLOGY_TTL, format="turtle")
    if p.rdf_text:
        if p.rdf_format == "json-ld":
            _check_jsonld(p.rdf_text)
        if p.rdf_format == "xml":
            check_xml(p.rdf_text, what="RDF/XML input")  # defusedxml, DTDs forbidden
        try:
            g.parse(data=p.rdf_text, format=p.rdf_format, publicID="urn:ucip:input/")
        except Exception as exc:
            raise InputValidationError(f"could not parse {p.rdf_format}: {type(exc).__name__}: {exc}") from None
    for tr in p.triples:
        g.add((_expand(tr.s, prefixes), _expand(tr.p, prefixes), _object(tr, prefixes)))
    if len(g) > MAX_TRIPLES * 2:
        raise InputValidationError(f"graph has {len(g)} triples (> {MAX_TRIPLES * 2})")
    for k, v in p.prefixes.items():
        g.bind(k, v, override=True)
    return g, prefixes


def _infer(g, semantics: str) -> int:
    import owlrl

    if semantics == "none":
        return 0
    if len(g) > MAX_INFERENCE_TRIPLES:
        raise InputValidationError(f"inference limited to {MAX_INFERENCE_TRIPLES} input triples (got {len(g)})")
    before = len(g)
    sem = {"rdfs": owlrl.RDFS_Semantics, "owlrl": owlrl.OWLRL_Semantics, "rdfs_owlrl": owlrl.RDFS_OWLRL_Semantics}[semantics]
    owlrl.DeductiveClosure(sem, axiomatic_triples=False, datatype_axioms=False).expand(g)
    return len(g) - before


def _short(g, term) -> str:
    from rdflib import Literal as Lit

    if isinstance(term, Lit):
        return str(term)
    try:
        return g.namespace_manager.normalizeUri(term)
    except Exception:
        return str(term)


def _check_query(q: str) -> None:
    stripped = re.sub(r"<[^>\s]*>", "<>", q)
    stripped = re.sub(r'"""(.|\n)*?"""|\'\'\'(.|\n)*?\'\'\'|"(\\.|[^"\\])*"|\'(\\.|[^\'\\])*\'', '""', stripped)
    stripped = re.sub(r"#[^\n]*", "", stripped)
    stripped = re.sub(r"[?$]\w+|[\w-]*:[\w-]+", " ", stripped)
    m = _FORBIDDEN_SPARQL.search(stripped)
    if m:
        raise InputValidationError(f"SPARQL keyword '{m.group(1).upper()}' is not allowed (read-only SELECT/ASK, local graph only)")


def _local_name(iri: str) -> str:
    return re.split(r"[#/:]", iri.rstrip("/#"))[-1]


def _label_corpus(g) -> list[dict[str, str]]:
    from rdflib import RDFS, BNode, URIRef
    from rdflib import Literal as Lit

    docs: dict[str, dict[str, str]] = {}
    for s in set(g.subjects()) | {o for o in g.objects() if isinstance(o, URIRef)}:
        if isinstance(s, BNode):
            continue
        docs[str(s)] = {"id": str(s), "label": _local_name(str(s)).replace("_", " "), "description": ""}
    for s, o in g.subject_objects(RDFS.label):
        if str(s) in docs and isinstance(o, Lit):
            docs[str(s)]["label"] += " " + str(o)
    for s, o in g.subject_objects(RDFS.comment):
        if str(s) in docs and isinstance(o, Lit):
            docs[str(s)]["description"] += " " + str(o)
    return list(docs.values())


def _tfidf_rank(docs: list[dict[str, str]], query: str, ngram_max: int = 2, analyzer: str = "word"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    texts = [f"{d['label']} {d['label']} {d.get('description', '')}".replace("_", " ") for d in docs]
    ngr = (1, ngram_max) if analyzer == "word" else (2, max(3, ngram_max + 2))
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngr, sublinear_tf=True, lowercase=True)
    try:
        X = vec.fit_transform(texts)
    except ValueError as exc:  # empty vocabulary
        raise InputValidationError(f"cannot build TF-IDF index: {exc}") from None
    q = vec.transform([query])
    return linear_kernel(q, X).ravel()


# ----------------------------------------------------------------------------- string similarity
def _normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def levenshtein_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def jaro_winkler(a: str, b: str, p: float = 0.1) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    win = max(max(la, lb) // 2 - 1, 0)
    ma, mb = [False] * la, [False] * lb
    m = 0
    for i, ca in enumerate(a):
        for j in range(max(0, i - win), min(lb, i + win + 1)):
            if not mb[j] and b[j] == ca:
                ma[i] = mb[j] = True
                m += 1
                break
    if m == 0:
        return 0.0
    t, k = 0, 0
    for i in range(la):
        if ma[i]:
            while not mb[k]:
                k += 1
            t += a[i] != b[k]
            k += 1
    jaro = (m / la + m / lb + (m - t / 2) / m) / 3
    pre = 0
    for ca, cb in zip(a[:4], b[:4], strict=False):
        if ca != cb:
            break
        pre += 1
    return jaro + pre * p * (1 - jaro)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# ----------------------------------------------------------------------------- property graph pattern
_NODE_RE = re.compile(r"\(\s*([A-Za-z_]\w*)?\s*(?::\s*([A-Za-z_]\w*))?\s*(\{[^{}]*\})?\s*\)")
_REL_RE = re.compile(r"(<)?-\[\s*([A-Za-z_]\w*)?\s*(?::\s*([A-Za-z_]\w*(?:\s*\|\s*[A-Za-z_]\w*)*))?\s*\]-(>)?")


def _parse_props(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    body = text.strip()[1:-1].strip()
    if not body:
        return {}
    out: dict[str, Any] = {}
    for m in re.finditer(r"\s*([A-Za-z_]\w*)\s*:\s*('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null)\s*(,|$)", body):
        k, v = m.group(1), m.group(2)
        if v[0] in "'\"":
            out[k] = v[1:-1]
        elif v in ("true", "false"):
            out[k] = v == "true"
        elif v == "null":
            out[k] = None
        else:
            out[k] = float(v) if any(c in v for c in ".eE") else int(v)
    consumed = re.sub(r"\s*([A-Za-z_]\w*)\s*:\s*('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null)\s*(,|$)", "", body)
    if consumed.strip():
        raise InputValidationError(f"cannot parse property map {text!r}")
    return out


def parse_pattern(pattern: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a restricted Cypher path pattern into node and relationship specs."""
    pos, s = 0, pattern.strip()
    nodes, rels = [], []
    anon = 0
    while True:
        m = _NODE_RE.match(s, pos)
        if not m:
            raise InputValidationError(f"expected node pattern at position {pos}: {s[pos:pos + 30]!r}")
        var = m.group(1) or f"_n{anon}"
        anon += 1
        nodes.append({"var": var, "label": m.group(2), "props": _parse_props(m.group(3))})
        pos = m.end()
        while pos < len(s) and s[pos].isspace():
            pos += 1
        if pos >= len(s):
            break
        r = _REL_RE.match(s, pos)
        if not r:
            raise InputValidationError(f"expected relationship pattern at position {pos}: {s[pos:pos + 30]!r}")
        left, right = bool(r.group(1)), bool(r.group(4))
        if left and right:
            raise InputValidationError("relationship cannot point both ways")
        types = [t.strip() for t in r.group(3).split("|")] if r.group(3) else None
        rels.append({"var": r.group(2), "types": types, "direction": "out" if right else "in" if left else "any"})
        pos = r.end()
        while pos < len(s) and s[pos].isspace():
            pos += 1
    if len(nodes) > 6:
        raise InputValidationError("patterns are limited to 6 nodes")
    return nodes, rels


def _cmp(a: Any, op: str, b: Any) -> bool:
    try:
        if op == "=":
            return a == b
        if op == "!=":
            return a != b
        if op == "contains":
            return isinstance(a, (str, list)) and b in a
        if op == "in":
            return isinstance(b, list) and a in b
        if a is None:
            return False
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
    except TypeError:
        return False


# ============================================================================= engine
class KnowledgeGraphEngine(Engine):
    id = "knowledge_graph"
    number = 18
    name = "Knowledge Graph Engine"
    description = ("Semantic knowledge representation: RDF graphs (rdflib), read-only SPARQL, RDFS/OWL-RL inference (owlrl), "
                   "SHACL validation (pyshacl), ontology extraction, property-graph pattern matching over NetworkX, entity "
                   "resolution, heuristic text extraction, TransE link prediction, TF-IDF semantic search, k-hop graph "
                   "retrieval with provenance and reified statement provenance. Ships the UCIP scientific ontology.")
    subsystem = "knowledge-and-reasoning"
    domains = ["science-of-science", "biomedicine", "engineering", "information-science", "general"]
    primary_packages = ["rdflib", "owlrl", "pyshacl", "networkx", "scikit-learn", "numpy"]
    optional_packages = ["neo4j", "owlready2", "pykeen", "qdrant-client"]
    data_modalities = ["rdf", "triples", "property_graph", "text", "ontology"]
    assumptions = ["Open-world semantics for RDF/OWL inference; SHACL validation is closed-world over the supplied graph.",
                   "Untrusted RDF is parsed locally only: remote JSON-LD contexts, DTDs, SPARQL SERVICE/FROM/LOAD are rejected."]
    limitations = [
        "Graphs are in-memory; inference limited to 20k input triples, graphs to 100k triples.",
        "The Cypher-like matcher supports a single path pattern of up to 6 nodes with label/type/property-equality "
        "constraints and a list of WHERE filters; no aggregation, OPTIONAL MATCH or variable-length paths.",
        "Entity/relation extraction is dictionary and trigger-word based (heuristic, no NLP model); outputs are candidates.",
        "TransE is a small numpy implementation (no GPU, no negative-sampling tricks beyond uniform corruption); "
        "it cannot model symmetric or 1-to-N relations well.",
        "Semantic search is lexical TF-IDF, not dense neural embeddings.",
        "Graph retrieval returns context subgraphs; it does not call any language model.",
    ]
    planned = ["neo4j driver adapter (Cypher against a live Neo4j database)", "owlready2 OWL-DL reasoning (HermiT/Pellet)",
               "pykeen embedding models (RotatE, ComplEx, ...)", "qdrant vector-database semantic search with dense embeddings",
               "RDF-star statements", "SPARQL CONSTRUCT/DESCRIBE"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Semantic query over inferred subclass closure (SPARQL finds instances of ucip:Hypothesis declared only via a "
                 "subclass, after RDFS inference) and SHACL validation against UCIP_SHAPES_TTL detects a Hypothesis with an "
                 "invalid status and Evidence linked to no hypothesis.")

    # ------------------------------------------------------------------ build
    @algorithm("build_graph", inputs=BuildInputs, capabilities=["rdf_graph_construction", "rdf_parsing", "provenance_reification"],
               backend="rdflib", requires=["rdflib"], complexity="O(n_triples)")
    def build_graph(self, p: BuildInputs, ctx) -> Out:
        """Build an RDF graph from JSON triples and/or Turtle/N-Triples/JSON-LD text; report statistics and serialize."""
        from rdflib import RDF, BNode, URIRef
        from rdflib import Literal as Lit

        if p.rdf_format in QUAD_FORMATS:
            return self._build_named(p)
        g, prefixes = _build(p)
        reified = 0
        if p.reify_provenance:
            reified = _reify_into(g, [t for t in p.triples if t.source or t.confidence is not None], prefixes)
        text = g.serialize(format=p.serialize_format)
        trunc = len(text) > p.max_serialized_chars
        pred_counts: dict[str, int] = {}
        for pr in g.predicates():
            k = _short(g, pr)
            pred_counts[k] = pred_counts.get(k, 0) + 1
        classes: dict[str, int] = {}
        for c in g.objects(None, RDF.type):
            k = _short(g, c)
            classes[k] = classes.get(k, 0) + 1
        out = Out({
            "n_triples": len(g),
            "n_subjects": len(set(g.subjects())),
            "n_predicates": len(pred_counts),
            "n_literals": sum(1 for o in g.objects() if isinstance(o, Lit)),
            "n_blank_nodes": len({t for t in g.all_nodes() if isinstance(t, BNode)}),
            "n_iris": len({t for t in g.all_nodes() if isinstance(t, URIRef)}),
            "predicate_counts": dict(sorted(pred_counts.items(), key=lambda kv: -kv[1])[:200]),
            "class_counts": dict(sorted(classes.items(), key=lambda kv: -kv[1])[:200]),
            "namespaces": {k: str(v) for k, v in g.namespaces() if k in prefixes or k in p.prefixes},
            "reified_statements": reified,
            "serialization_format": p.serialize_format,
            "serialized": text[: p.max_serialized_chars],
            "serialized_truncated": trunc,
        })
        out.check("non_empty_graph", len(g) > 0, len(g), severity="warning")
        if trunc:
            out.warnings.append(f"serialization truncated to {p.max_serialized_chars} characters")
        if pred_counts:
            top = list(out.outputs["predicate_counts"].items())[:30]
            out.visualizations.append(viz.bar("Predicate usage", [k for k, _ in top], [v for _, v in top], "triples"))
        return out

    # ------------------------------------------------------------------ SPARQL
    def _build_named(self, p: BuildInputs) -> Out:
        """build_graph for TriG / N-Quads input: per-graph statistics; serialized only in a quad format."""
        if p.serialize_format not in QUAD_FORMATS:
            raise InputValidationError(f"the input has named graphs; serialize_format '{p.serialize_format}' would drop "
                                       "their names: use trig or nquads")
        if p.reify_provenance:
            raise InputValidationError("reify_provenance is not supported with named graphs")
        ds, _ = _build_dataset(p)
        per: dict[str, int] = {}
        default_id = ds.default_context.identifier
        for _s, _p, _o, ctxg in ds.quads((None, None, None, None)):
            ident = getattr(ctxg, "identifier", ctxg)  # a Graph or its identifier, depending on the rdflib version
            name = "default" if ident is None or ident == default_id else str(ident)
            per[name] = per.get(name, 0) + 1
        text = ds.serialize(format=p.serialize_format)
        trunc = len(text) > p.max_serialized_chars
        out = Out({"n_quads": sum(per.values()), "named_graphs": {k: v for k, v in sorted(per.items()) if k != "default"},
                   "default_graph_triples": per.get("default", 0), "serialization_format": p.serialize_format,
                   "serialized": text[: p.max_serialized_chars], "serialized_truncated": trunc})
        out.check("non_empty_graph", sum(per.values()) > 0, sum(per.values()), severity="warning")
        if trunc:
            out.warnings.append(f"serialization truncated to {p.max_serialized_chars} characters")
        return out

    @algorithm("sparql_query", inputs=SparqlInputs, capabilities=["sparql_query", "semantic_query"],
               backend="rdflib SPARQL 1.1 (+ owlrl closure)", requires=["rdflib", "owlrl"],
               assumptions=["Query results reflect only the supplied graph (and inferred triples when inference is on)"])
    def sparql_query(self, p: SparqlInputs, ctx) -> Out:
        """Run a read-only SPARQL SELECT or ASK query, optionally over the RDFS/OWL-RL closure."""
        from rdflib.plugins.sparql import prepareQuery

        _check_query(p.query)
        if p.rdf_format in QUAD_FORMATS:
            if p.inference != "none":
                raise InputValidationError("inference over named graphs is not supported; use inference='none'")
            g, _ = _build_dataset(p)
        else:
            g, _ = _build(p)
        n_in = _infer(g, p.inference)
        try:
            pq = prepareQuery(p.query, initNs={k: v for k, v in g.namespaces()})
        except Exception as exc:
            raise InputValidationError(f"SPARQL parse error: {exc}") from None
        qtype = pq.algebra.name
        if qtype not in ("SelectQuery", "AskQuery"):
            raise InputValidationError(f"only SELECT and ASK queries are allowed (got {qtype})")
        res = g.query(pq)
        out_d: dict[str, Any] = {"query_type": "ASK" if qtype == "AskQuery" else "SELECT", "inference": p.inference,
                                 "inferred_triples": n_in,
                                 "graph_size": sum(1 for _ in g.quads((None, None, None, None)))
                                 if p.rdf_format in QUAD_FORMATS else len(g)}
        if qtype == "AskQuery":
            out_d["answer"] = bool(res.askAnswer)
            return Out(out_d)
        vars_ = [str(v) for v in res.vars]
        rows = []
        for i, row in enumerate(res):
            if i >= p.limit:
                break
            rows.append({v: (None if row[j] is None else _short(g, row[j])) for j, v in enumerate(vars_)})
        out_d.update({"variables": vars_, "bindings": rows, "n_results": len(rows), "truncated": len(rows) >= p.limit})
        out = Out(out_d)
        out.visualizations.append(viz.table("SPARQL results", vars_, [[r[v] for v in vars_] for r in rows]))
        if p.inference != "none":
            out.assumptions.append(f"Results include triples entailed under {p.inference} semantics.")
        return out

    # ------------------------------------------------------------------ inference
    @algorithm("infer", inputs=InferInputs, capabilities=["rdfs_inference", "owl_rl_reasoning", "semantic_reasoning"],
               backend="owlrl.DeductiveClosure", requires=["rdflib", "owlrl"], complexity="polynomial fixpoint (worst-case O(n^3))",
               assumptions=["Monotone rule-based entailment; OWL-RL is a sound but incomplete fragment of OWL 2 DL"])
    def infer(self, p: InferInputs, ctx) -> Out:
        """Materialize the RDFS / OWL-RL deductive closure and list newly entailed triples."""
        from rdflib import BNode

        g, _ = _build(p)
        before = set(g)
        n_new = _infer(g, p.semantics)
        new = sorted((t for t in g if t not in before), key=lambda t: tuple(str(x) for x in t))  # graph order is hash-dependent
        informative = [t for t in new if not any(isinstance(x, BNode) for x in t) and t[0] != t[2]]
        sample = [[_short(g, x) for x in t] for t in informative[: p.sample]]
        out = Out({"semantics": p.semantics, "input_triples": len(before), "closure_triples": len(g),
                   "inferred_triples": n_new, "informative_inferred": len(informative), "sample": sample})
        out.check("closure_superset", len(g) >= len(before), None)
        out.visualizations.append(viz.table("Sample of inferred triples", ["subject", "predicate", "object"], sample))
        return out

    # ------------------------------------------------------------------ SHACL
    @algorithm("shacl_validate", inputs=ShaclInputs, capabilities=["shacl_validation", "ontology_constraint_validation"],
               backend="pyshacl.validate", requires=["rdflib", "pyshacl"],
               assumptions=["Closed-world validation of the supplied data graph (plus inference if enabled)"])
    def shacl_validate(self, p: ShaclInputs, ctx) -> Out:
        """Validate the data graph against SHACL shapes (UCIP shapes by default); report violations."""
        import pyshacl
        from rdflib import Namespace

        g, _ = _build(p)
        shapes = _new_graph()
        try:
            shapes.parse(data=p.shapes_text or UCIP_SHAPES_TTL, format="turtle")
        except Exception as exc:
            raise InputValidationError(f"could not parse shapes: {exc}") from None
        ont = _new_graph()
        ont.parse(data=UCIP_ONTOLOGY_TTL, format="turtle")
        conforms, report_g, report_text = pyshacl.validate(
            g, shacl_graph=shapes, ont_graph=ont if p.include_ucip_ontology or p.shapes_text is None else None,
            inference=p.inference, abort_on_first=False, allow_warnings=True, do_owl_imports=False)
        SH = Namespace("http://www.w3.org/ns/shacl#")
        results = []
        for r in report_g.subjects(SH.resultSeverity, None):
            def one(pred, _r=r):
                v = report_g.value(_r, pred)
                return None if v is None else _short(g, v)
            results.append({"focus_node": one(SH.focusNode), "path": one(SH.resultPath), "value": one(SH.value),
                            "severity": one(SH.resultSeverity), "constraint": one(SH.sourceConstraintComponent),
                            "shape": one(SH.sourceShape), "message": one(SH.resultMessage)})
            if len(results) >= p.max_results:
                break
        results.sort(key=lambda d: (str(d["focus_node"]), str(d["path"])))
        out = Out({"conforms": bool(conforms), "n_violations": len(results), "results": results,
                   "violating_nodes": sorted({str(r["focus_node"]) for r in results}),
                   "report_text": report_text[:20000], "inference": p.inference,
                   "shapes": "UCIP_SHAPES_TTL" if p.shapes_text is None else "user"})
        out.check("report_consistent", bool(conforms) == (not any(r["severity"] == "sh:Violation" for r in results)),
                  None, severity="warning")
        if results:
            out.visualizations.append(viz.table("SHACL violations", ["focus_node", "path", "severity", "message"],
                                                [[r["focus_node"], r["path"], r["severity"], r["message"]] for r in results]))
        return out

    # ------------------------------------------------------------------ ontology
    @algorithm("ontology_summary", inputs=OntologyInputs, capabilities=["ontology_management", "class_hierarchy_extraction"],
               backend="rdflib", requires=["rdflib"])
    def ontology_summary(self, p: OntologyInputs, ctx) -> Out:
        """Extract classes, properties (domain/range/characteristics) and the subclass hierarchy of an ontology."""
        from rdflib import OWL, RDF, RDFS, BNode, URIRef

        if not p.triples and not p.rdf_text and p.use_ucip_ontology_if_empty:
            p = p.model_copy(update={"include_ucip_ontology": True})
        g, _ = _build(p)
        classes = {c for c in g.subjects(RDF.type, OWL.Class)} | {c for c in g.subjects(RDF.type, RDFS.Class)}
        sub = [(s, o) for s, o in g.subject_objects(RDFS.subClassOf) if isinstance(s, URIRef) and isinstance(o, URIRef)]
        classes |= {x for pair in sub for x in pair}
        classes = {c for c in classes if not isinstance(c, BNode)}
        kinds = {OWL.ObjectProperty: "object", OWL.DatatypeProperty: "datatype", RDF.Property: "rdf",
                 OWL.AnnotationProperty: "annotation"}
        props: dict[Any, dict[str, Any]] = {}
        for k, kind in kinds.items():
            for pr in g.subjects(RDF.type, k):
                d = props.setdefault(pr, {"iri": _short(g, pr), "kind": kind, "characteristics": []})
                d["domain"] = [_short(g, x) for x in g.objects(pr, RDFS.domain)]
                d["range"] = [_short(g, x) for x in g.objects(pr, RDFS.range)]
                d["label"] = str(g.value(pr, RDFS.label) or "")
        for ch in ("TransitiveProperty", "SymmetricProperty", "FunctionalProperty", "InverseFunctionalProperty"):
            for pr in g.subjects(RDF.type, OWL[ch]):
                if pr in props:
                    props[pr]["characteristics"].append(ch)
        dg = nx.DiGraph()
        dg.add_nodes_from(_short(g, c) for c in classes)
        dg.add_edges_from((_short(g, o), _short(g, s)) for s, o in sub)
        roots = sorted(n for n in dg.nodes if dg.in_degree(n) == 0)

        def tree(n: str, depth: int = 0) -> dict[str, Any]:
            kids = sorted(dg.successors(n)) if depth < 20 else []
            return {"class": n, "children": [tree(k, depth + 1) for k in kids]}

        from ucip.engines._shared.graphs import canonical_cycles

        cycles = canonical_cycles(nx.simple_cycles(dg)) if dg.number_of_nodes() < 5000 else []
        class_info = [{"iri": _short(g, c), "label": str(g.value(c, RDFS.label) or ""),
                       "comment": str(g.value(c, RDFS.comment) or ""),
                       "superclasses": sorted(_short(g, o) for o in g.objects(c, RDFS.subClassOf) if isinstance(o, URIRef)),
                       "n_instances": len(set(g.subjects(RDF.type, c)))} for c in sorted(classes, key=str)]
        out = Out({"n_classes": len(classes), "n_properties": len(props), "classes": class_info,
                   "properties": sorted(props.values(), key=lambda d: d["iri"]), "roots": roots,
                   "hierarchy": [tree(r) for r in roots], "subclass_cycles": cycles[:20],
                   "max_depth": max((nx.dag_longest_path_length(dg) if nx.is_directed_acyclic_graph(dg) else -1), 0) if len(dg) else 0})
        out.check("hierarchy_acyclic", not cycles, cycles[:5], severity="warning")
        out.outputs["ontologies"] = _ontology_versions(g, out)
        out.visualizations.append(viz.network("Class hierarchy", [{"id": n, "label": n} for n in dg.nodes],
                                              [{"source": u, "target": v} for u, v in dg.edges], directed=True))
        return out

    # ------------------------------------------------------------------ property graph
    @algorithm("property_graph_match", inputs=PropertyGraphInputs, capabilities=["property_graph", "graph_pattern_matching",
               "cypher_like_query"], backend="networkx (backtracking subgraph matcher)",
               complexity="O(|V| * d^(k-1)) for a k-node path pattern with max degree d")
    def property_graph_match(self, p: PropertyGraphInputs, ctx) -> Out:
        """Match a restricted Cypher path pattern (a:Label {k: v})-[:REL]->(b:Label) with WHERE filters."""
        g = nx.MultiDiGraph()
        for n in p.nodes:
            g.add_node(n.id, labels=set(n.labels), props=n.properties)
        for i, e in enumerate(p.edges):
            if e.source not in g or e.target not in g:
                raise InputValidationError(f"edge {i} references unknown node(s): {e.source} -> {e.target}")
            g.add_edge(e.source, e.target, key=i, type=e.type, props=e.properties)
        nspec, rspec = parse_pattern(p.pattern)
        vars_ = [n["var"] for n in nspec] + [r["var"] for r in rspec if r["var"]]
        if len(set(vars_)) != len(vars_):
            raise InputValidationError("repeated variables in pattern are not supported")
        filters: dict[str, list[PGFilter]] = {}
        for f in p.where:
            if f.var not in vars_:
                raise InputValidationError(f"WHERE references unknown variable '{f.var}'")
            filters.setdefault(f.var, []).append(f)

        def props_ok(var: str, props: dict[str, Any]) -> bool:
            return all(_cmp(props.get(f.property), f.op, f.value) for f in filters.get(var, []))

        def node_ok(i: int, nid: str) -> bool:
            spec, d = nspec[i], g.nodes[nid]
            if spec["label"] and spec["label"] not in d["labels"]:
                return False
            if any(d["props"].get(k) != v for k, v in spec["props"].items()):
                return False
            return props_ok(spec["var"], d["props"])

        def edges_from(nid: str, r: dict[str, Any]):
            if r["direction"] in ("out", "any"):
                for _, v, k, d in g.out_edges(nid, keys=True, data=True):
                    yield v, k, d
            if r["direction"] in ("in", "any"):
                for u, _, k, d in g.in_edges(nid, keys=True, data=True):
                    yield u, k, d

        matches: list[dict[str, Any]] = []

        def extend(i: int, binding: list[str], ebind: list[int]) -> None:
            if len(matches) >= p.limit:
                return
            if i == len(rspec):
                m = {nspec[j]["var"]: binding[j] for j in range(len(nspec)) if not nspec[j]["var"].startswith("_n")}
                for j, r in enumerate(rspec):
                    if r["var"]:
                        e = p.edges[ebind[j]]
                        m[r["var"]] = {"type": e.type, "source": e.source, "target": e.target, "properties": e.properties}
                matches.append(m)
                return
            r = rspec[i]
            for nxt, k, d in edges_from(binding[-1], r):
                if r["types"] and d["type"] not in r["types"]:
                    continue
                if k in ebind or nxt in binding:
                    continue
                if r["var"] and not props_ok(r["var"], d["props"]):
                    continue
                if node_ok(i + 1, nxt):
                    extend(i + 1, binding + [nxt], ebind + [k])

        for n_i, nid in enumerate(g.nodes):
            if n_i % 1000 == 0:
                ctx.check_cancelled()
            if node_ok(0, nid):
                extend(0, [nid], [])
            if len(matches) >= p.limit:
                break
        cols = [n["var"] for n in nspec if not n["var"].startswith("_n")]
        out = Out({"pattern": {"nodes": nspec, "relationships": rspec}, "n_matches": len(matches), "matches": matches,
                   "truncated": len(matches) >= p.limit,
                   "graph": {"n_nodes": g.number_of_nodes(), "n_edges": g.number_of_edges(),
                             "labels": sorted({lb for _, d in g.nodes(data=True) for lb in d["labels"]}),
                             "relationship_types": sorted({d["type"] for *_, d in g.edges(data=True)})}})
        out.visualizations.append(viz.table("Pattern matches", cols, [[m.get(c) for c in cols] for m in matches]))
        return out

    # ------------------------------------------------------------------ entity resolution
    @algorithm("entity_resolution", inputs=EntityResolutionInputs, capabilities=["entity_resolution", "record_linkage", "deduplication"],
               backend="numpy (Jaro-Winkler / normalized Levenshtein + blocking + union-find)",
               complexity="O(sum over blocks of b^2 * L^2)",
               assumptions=["Name similarity is a proxy for identity; transitive closure (union-find) may chain dissimilar records"])
    def entity_resolution(self, p: EntityResolutionInputs, ctx) -> Out:
        """Resolve duplicate entities by string similarity with blocking and union-find clustering."""
        recs = p.records
        ids = [r.id for r in recs]
        if len(set(ids)) != len(ids):
            raise InputValidationError("record ids must be unique")
        norm = [_normalize(r.name) for r in recs]
        sim = jaro_winkler if p.similarity == "jaro_winkler" else levenshtein_similarity
        if p.blocking == "none":
            if len(recs) > 2000:
                raise InputValidationError("blocking='none' is limited to 2000 records")
            blocks = {"all": list(range(len(recs)))}
        else:
            blocks: dict[str, list[int]] = {}
            for i, s in enumerate(norm):
                keys = {s[: p.prefix_length]} if p.blocking == "prefix" else set(s.split()) or {""}
                for k in keys:
                    blocks.setdefault(k, []).append(i)
        seen: set[tuple[int, int]] = set()
        pairs = []
        uf = _UnionFind(len(recs))
        n_cmp = 0
        for bi, members in enumerate(blocks.values()):
            if bi % 200 == 0:
                ctx.check_cancelled()
            if len(members) > 3000:
                raise InputValidationError("a blocking key groups more than 3000 records; use a more selective blocking")
            for a_i, a in enumerate(members):
                for b in members[a_i + 1:]:
                    key = (min(a, b), max(a, b))
                    if key in seen:
                        continue
                    seen.add(key)
                    n_cmp += 1
                    s = sim(norm[a], norm[b])
                    for attr, w in p.attribute_weights.items():
                        va, vb = recs[a].attributes.get(attr), recs[b].attributes.get(attr)
                        if va is not None and va == vb:
                            s = min(1.0, s + w)
                    if s >= p.threshold:
                        pairs.append({"a": ids[key[0]], "b": ids[key[1]], "similarity": round(s, 6)})
                        uf.union(*key)
        clusters: dict[int, list[str]] = {}
        for i in range(len(recs)):
            clusters.setdefault(uf.find(i), []).append(ids[i])
        cl = sorted(clusters.values(), key=lambda c: (-len(c), c[0]))
        out_d: dict[str, Any] = {"n_records": len(recs), "n_blocks": len(blocks), "n_comparisons": n_cmp,
                                 "reduction_ratio": 1 - n_cmp / (len(recs) * (len(recs) - 1) / 2),
                                 "matched_pairs": sorted(pairs, key=lambda d: -d["similarity"]),
                                 "clusters": cl, "n_clusters": len(cl),
                                 "canonical": {c[0]: c for c in cl if len(c) > 1}}
        if p.ground_truth:
            truth = p.ground_truth
            pred_pairs = {(a, b) for c in cl for i, a in enumerate(sorted(c)) for b in sorted(c)[i + 1:]}
            by_true: dict[str, list[str]] = {}
            for rid in ids:
                by_true.setdefault(str(truth.get(rid, rid)), []).append(rid)
            true_pairs = {(a, b) for c in by_true.values() for i, a in enumerate(sorted(c)) for b in sorted(c)[i + 1:]}
            tp = len(pred_pairs & true_pairs)
            prec = tp / len(pred_pairs) if pred_pairs else 1.0
            rec = tp / len(true_pairs) if true_pairs else 1.0
            out_d["evaluation"] = {"pairwise_precision": prec, "pairwise_recall": rec,
                                   "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
        out = Out(out_d)
        out.warnings.append("Similarity threshold is a heuristic; review merged clusters before treating them as identical entities.")
        return out

    # ------------------------------------------------------------------ extraction
    @algorithm("extract_entities_relations", inputs=ExtractionInputs, capabilities=["entity_extraction", "relation_extraction",
               "text_to_graph"], backend="regex dictionary + trigger words (heuristic)",
               assumptions=["Entities are dictionary terms or capitalized phrases; a relation is asserted when a trigger "
                            "word occurs between two entities in the same sentence"])
    def extract_entities_relations(self, p: ExtractionInputs, ctx) -> Out:
        """Heuristic dictionary/trigger-word extraction of entities and relations from text into candidate triples."""
        sentences = [(m.start(), m.group(0)) for m in re.finditer(r"[^.!?\n]+[.!?]?", p.text)]
        dict_terms = sorted(p.dictionary.items(), key=lambda kv: -len(kv[0]))
        dict_res = [(re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I), term, typ) for term, typ in dict_terms if term.strip()]
        cap_re = re.compile(r"\b([A-Z][a-zA-Z0-9\-]+(?:\s+(?:of|the|and|for|de|von)?\s*[A-Z][a-zA-Z0-9\-]+)+)\b")
        entities, relations, triples = [], [], []
        for s_i, (off, sent) in enumerate(sentences):
            if s_i % 500 == 0:
                ctx.check_cancelled()
            taken = np.zeros(len(sent), bool)
            found = []
            for rx, term, typ in dict_res:
                for m in rx.finditer(sent):
                    if taken[m.start():m.end()].any():
                        continue
                    taken[m.start():m.end()] = True
                    found.append({"text": m.group(0), "canonical": term, "type": typ, "start": off + m.start(),
                                  "end": off + m.end(), "sentence": s_i, "method": "dictionary"})
            if p.capitalized_phrases:
                for m in cap_re.finditer(sent):
                    if taken[m.start():m.end()].any():
                        continue
                    taken[m.start():m.end()] = True
                    found.append({"text": m.group(0), "canonical": m.group(0), "type": "CANDIDATE", "start": off + m.start(),
                                  "end": off + m.end(), "sentence": s_i, "method": "capitalization_heuristic"})
            found.sort(key=lambda d: d["start"])
            entities.extend(found)
            low = sent.lower()
            for rel in p.relations:
                for i, a in enumerate(found):
                    for b in found[i + 1:]:
                        if rel.subject_types and a["type"] not in rel.subject_types:
                            continue
                        if rel.object_types and b["type"] not in rel.object_types:
                            continue
                        between = low[a["end"] - off:b["start"] - off]
                        hit = next((t for t in rel.triggers if re.search(r"(?<!\w)" + re.escape(t.lower()) + r"(?!\w)", between)), None)
                        if hit:
                            relations.append({"subject": a["canonical"], "predicate": rel.predicate, "object": b["canonical"],
                                              "trigger": hit, "sentence": s_i, "evidence": sent.strip()[:500]})
                            triples.append({"s": a["canonical"], "p": rel.predicate, "o": b["canonical"],
                                            "source": f"text:sentence:{s_i}", "confidence": 0.5})
        out = Out({"entities": entities[:20000], "relations": relations[:20000], "triples": triples[:20000],
                   "n_sentences": len(sentences), "n_entities": len(entities), "n_relations": len(relations),
                   "label": "heuristic_candidates"})
        out.warnings.append("Extraction is heuristic (dictionary/capitalization/trigger words); treat outputs as candidates to review. "
                            "The fixed confidence 0.5 is a placeholder prior, not a calibrated probability.")
        return out

    # ------------------------------------------------------------------ embeddings
    @algorithm("transe_link_prediction", inputs=EmbeddingInputs, capabilities=["knowledge_graph_embeddings", "link_prediction",
               "knowledge_graph_completion"], backend="numpy TransE (margin ranking, minibatch SGD)", deterministic=False,
               complexity="O(epochs * n_triples * dim) training; O(n_test * n_entities * dim) evaluation",
               references=["Bordes et al. 2013, Translating Embeddings for Modeling Multi-relational Data"],
               assumptions=["Relations act as translations h + r ≈ t; held-out triples come from the same distribution"])
    def transe_link_prediction(self, p: EmbeddingInputs, ctx) -> Out:
        """Train TransE embeddings and evaluate filtered link prediction (MRR, Hits@k) on held-out triples."""
        rng = ctx.rng()
        all_tr = [tuple(t) for t in p.triples]
        if p.test_triples is not None:
            train, test = list(dict.fromkeys(all_tr)), list(dict.fromkeys(tuple(t) for t in p.test_triples))
        else:
            uniq = list(dict.fromkeys(all_tr))
            perm = rng.permutation(len(uniq))
            n_test = max(1, int(round(p.test_fraction * len(uniq))))
            test = [uniq[i] for i in perm[:n_test]]
            train = [uniq[i] for i in perm[n_test:]]
        ents = sorted({x for h, _, t in train + test for x in (h, t)})
        rels = sorted({r for _, r, _ in train + test})
        ei, ri = {e: i for i, e in enumerate(ents)}, {r: i for i, r in enumerate(rels)}
        train_seen = {x for h, _, t in train for x in (h, t)}
        unseen = [t for t in test if t[0] not in train_seen or t[2] not in train_seen]
        Tr = np.array([[ei[h], ri[r], ei[t]] for h, r, t in train])
        Te = np.array([[ei[h], ri[r], ei[t]] for h, r, t in test])
        n_e, n_r, d = len(ents), len(rels), p.dim
        bound = 6 / np.sqrt(d)
        E = rng.uniform(-bound, bound, (n_e, d))
        R = rng.uniform(-bound, bound, (n_r, d))
        R /= np.linalg.norm(R, axis=1, keepdims=True)

        def dist(h, r, t):
            diff = h + r - t
            return np.abs(diff).sum(-1) if p.norm == 1 else np.sqrt((diff ** 2).sum(-1) + 1e-12)

        def grad_dir(diff):
            return np.sign(diff) if p.norm == 1 else diff / np.sqrt((diff ** 2).sum(-1, keepdims=True) + 1e-12)

        losses = []
        lr = p.learning_rate
        for ep in range(p.epochs):
            if ep % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(ep / p.epochs, "training TransE")
            E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1.0)
            order = rng.permutation(len(Tr))
            ep_loss = 0.0
            for st in range(0, len(order), p.batch_size):
                b = Tr[order[st:st + p.batch_size]]
                corrupt = b.copy()
                head = rng.random(len(b)) < 0.5
                rnd = rng.integers(0, n_e, len(b))
                corrupt[head, 0] = rnd[head]
                corrupt[~head, 2] = rnd[~head]
                dp = E[b[:, 0]] + R[b[:, 1]] - E[b[:, 2]]
                dn = E[corrupt[:, 0]] + R[corrupt[:, 1]] - E[corrupt[:, 2]]
                loss = p.margin + dist(E[b[:, 0]], R[b[:, 1]], E[b[:, 2]]) - dist(E[corrupt[:, 0]], R[corrupt[:, 1]], E[corrupt[:, 2]])
                act = loss > 0
                ep_loss += float(loss[act].sum())
                if not act.any():
                    continue
                gp, gn = grad_dir(dp[act]), grad_dir(dn[act])
                bp, bn = b[act], corrupt[act]
                gE = np.zeros_like(E)
                gR = np.zeros_like(R)
                np.add.at(gE, bp[:, 0], gp)
                np.add.at(gE, bp[:, 2], -gp)
                np.add.at(gR, bp[:, 1], gp - gn)
                np.add.at(gE, bn[:, 0], -gn)
                np.add.at(gE, bn[:, 2], gn)
                E -= lr * gE
                R -= lr * gR
            losses.append(ep_loss / max(len(Tr), 1))
        known = {(int(h), int(r), int(t)) for h, r, t in np.vstack([Tr, Te])}
        tails_of: dict[tuple[int, int], set[int]] = {}
        heads_of: dict[tuple[int, int], set[int]] = {}
        for h, r, t in known:
            tails_of.setdefault((h, r), set()).add(t)
            heads_of.setdefault((r, t), set()).add(h)
        ranks = []
        for i, (h, r, t) in enumerate(Te):
            if i % 200 == 0:
                ctx.check_cancelled()
            sc = dist(E[h] + R[r], 0, E)
            filt = [x for x in tails_of[(h, r)] if x != t]
            sc[filt] = np.inf
            ranks.append(1 + int(np.sum(sc < sc[t])))
            sc = dist(E, R[r], E[t])
            filt = [x for x in heads_of[(r, t)] if x != h]
            sc[filt] = np.inf
            ranks.append(1 + int(np.sum(sc < sc[h])))
        ranks_a = np.array(ranks, float)
        mrr = float(np.mean(1 / ranks_a))
        hits = {f"hits@{k}": float(np.mean(ranks_a <= k)) for k in p.hits_at}
        rand_mrr = float(np.mean([np.mean(1 / np.arange(1, n_e + 1))]))
        preds = []
        for h, r in p.predict:
            if h not in ei or r not in ri:
                preds.append({"head": h, "relation": r, "error": "unknown entity or relation"})
                continue
            sc = dist(E[ei[h]] + R[ri[r]], 0, E)
            top = np.argsort(sc)[: p.top_k + 1]
            preds.append({"head": h, "relation": r, "candidates": [{"tail": ents[j], "distance": float(sc[j]),
                          "known": (ei[h], ri[r], int(j)) in known} for j in top if ents[j] != h][: p.top_k]})
        out = Out({"n_entities": n_e, "n_relations": n_r, "n_train": len(Tr), "n_test": len(Te), "mrr": mrr, **hits,
                   "mean_rank": float(ranks_a.mean()), "random_baseline_mrr": rand_mrr,
                   "improvement_over_random": mrr / rand_mrr if rand_mrr > 0 else None,
                   "test_triples_with_unseen_entities": len(unseen), "loss_curve": losses, "predictions": preds,
                   "evaluation": "filtered ranking, head and tail replacement"})
        out.check("finite_embeddings", bool(np.isfinite(E).all() and np.isfinite(R).all()), None)
        out.check("better_than_random", mrr > 2 * rand_mrr, {"mrr": mrr, "random": rand_mrr}, severity="warning")
        if unseen:
            out.warnings.append(f"{len(unseen)} test triples involve entities absent from training; they cannot be predicted meaningfully.")
        out.uncertainty.append(UncertaintyEstimate(quantity="mrr", estimate=mrr,
                                                   std=float(np.std(1 / ranks_a) / np.sqrt(len(ranks_a))),
                                                   kind="standard_error", source="epistemic", method="SE over test ranks",
                                                   interpretation="Sampling uncertainty of MRR over the held-out set only; ignores split/seed variability."))
        out.visualizations.append(viz.line("TransE training loss", list(range(1, len(losses) + 1)), {"loss": losses}, "epoch", "mean hinge loss"))
        return out

    # ------------------------------------------------------------------ semantic search
    @algorithm("semantic_search", inputs=SearchInputs, capabilities=["semantic_search", "entity_search"],
               backend="scikit-learn TF-IDF cosine", requires=["sklearn"],
               assumptions=["Relevance is approximated by lexical TF-IDF overlap of labels and descriptions"])
    def semantic_search(self, p: SearchInputs, ctx) -> Out:
        """Rank entities by TF-IDF cosine similarity of their labels/descriptions to a text query."""
        if p.documents:
            docs = [d.model_dump() for d in p.documents]
        else:
            g, _ = _build(p)
            docs = _label_corpus(g)
        if not docs:
            raise InputValidationError("no documents: provide documents or a graph with resources")
        sc = _tfidf_rank(docs, p.query, p.ngram_max, p.analyzer)
        order = np.argsort(-sc, kind="stable")[: p.top_k]
        hits = [{"id": docs[i]["id"], "label": docs[i]["label"].strip(), "score": float(sc[i])} for i in order if sc[i] > 0]
        out = Out({"query": p.query, "n_documents": len(docs), "results": hits, "method": f"tfidf-{p.analyzer}"})
        if not hits:
            out.warnings.append("No lexical overlap between query and corpus.")
        out.visualizations.append(viz.bar("Search scores", [h["label"][:40] for h in hits], [h["score"] for h in hits], "cosine"))
        return out

    # ------------------------------------------------------------------ graph retrieval
    @algorithm("graph_retrieve", inputs=RetrievalInputs, capabilities=["graph_retrieval", "graphrag_context", "provenance"],
               backend="TF-IDF seed matching + networkx k-hop ego graph", requires=["sklearn"],
               assumptions=["Relevant context lies within k hops of lexically matched seed entities"])
    def graph_retrieve(self, p: RetrievalInputs, ctx) -> Out:
        """GraphRAG-style retrieval: match seed entities to a query, return their k-hop subgraph as context with provenance."""
        from rdflib import RDF, BNode, URIRef
        from rdflib import Literal as Lit

        g, _ = _build(p)
        # provenance from reified statements
        prov: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        UC = UCIP_NS
        for st in g.subjects(RDF.type, RDF.Statement):
            key = (str(g.value(st, RDF.subject)), str(g.value(st, RDF.predicate)), str(g.value(st, RDF.object)))
            src = g.value(st, URIRef(UC + "source")) or g.value(st, URIRef("http://www.w3.org/ns/prov#wasDerivedFrom"))
            conf = g.value(st, URIRef(UC + "confidence"))
            prov.setdefault(key, []).append({"source": None if src is None else str(src),
                                             "confidence": None if conf is None else float(conf)})
        reif_nodes = set(g.subjects(RDF.type, RDF.Statement))
        docs = _label_corpus(g)
        docs = [d for d in docs if URIRef(d["id"]) not in reif_nodes]
        if not docs:
            raise InputValidationError("graph has no resources to retrieve")
        sc = _tfidf_rank(docs, p.query)
        order = [i for i in np.argsort(-sc, kind="stable")[: p.seeds] if sc[i] > p.min_score]
        seeds = [docs[i]["id"] for i in order]
        ug = nx.Graph()
        for s, pr, o in g:
            if isinstance(s, BNode) or s in reif_nodes or isinstance(o, (Lit, BNode)):
                continue
            if pr in (RDF.subject, RDF.predicate, RDF.object):
                continue
            ug.add_edge(str(s), str(o))
        keep: set[str] = set()
        for sd in seeds:
            if sd in ug:
                keep |= set(nx.ego_graph(ug, sd, radius=p.hops).nodes)
            else:
                keep.add(sd)
        ctx_triples = []
        for s, pr, o in g:
            if len(ctx_triples) >= p.max_triples:
                break
            if s in reif_nodes or isinstance(s, BNode) or str(s) not in keep:
                continue
            if isinstance(o, URIRef) and str(o) not in keep and pr != RDF.type:
                continue
            if isinstance(o, BNode):
                continue
            key = (str(s), str(pr), str(o))
            ctx_triples.append({"s": _short(g, s), "p": _short(g, pr), "o": _short(g, o), "provenance": prov.get(key, [])})
        ctx_triples.sort(key=lambda d: (d["s"], d["p"], d["o"]))
        lines = [f"{t['s']} {t['p']} {t['o']}" + (f"  [source: {', '.join(str(x['source']) for x in t['provenance'])}]"
                                                    if t["provenance"] else "") for t in ctx_triples]
        out = Out({"query": p.query, "seeds": [{"id": docs[i]["id"], "label": docs[i]["label"].strip(), "score": float(sc[i])} for i in order],
                   "hops": p.hops, "n_context_nodes": len(keep), "context_triples": ctx_triples,
                   "context_text": "\n".join(lines), "truncated": len(ctx_triples) >= p.max_triples,
                   "note": "Retrieved context only; no language model is called."})
        if not seeds:
            out.warnings.append("no entity matched the query above min_score")
        nodes = [{"id": n, "label": _local_name(n), "group": "seed" if n in seeds else "context"} for n in keep]
        edges = [{"source": str(s), "target": str(o)} for s, _, o in g if str(s) in keep and str(o) in keep and str(s) != str(o)]
        out.visualizations.append(viz.network("Retrieved subgraph", nodes, edges, directed=True))
        return out

    # ------------------------------------------------------------------ provenance
    @algorithm("reify_statements", inputs=ReifyInputs, capabilities=["provenance", "statement_reification", "evidence_aggregation"],
               backend="rdflib (rdf:Statement reification)", requires=["rdflib"],
               assumptions=["noisy_or combination assumes sources are independent"])
    def reify_statements(self, p: ReifyInputs, ctx) -> Out:
        """Reify statements with source/confidence (rdf:Statement), aggregate per-statement confidence, filter and serialize."""
        prefixes = {**_STD_PREFIXES, **p.prefixes}
        g = _new_graph()
        n = _reify_into(g, p.statements, prefixes, assert_base=True)
        agg: dict[tuple[str, str, str], list[Triple]] = {}
        for t in p.statements:
            agg.setdefault((t.s, t.p, str(t.o)), []).append(t)
        table = []
        for (s, pr, o), lst in agg.items():
            confs = [t.confidence for t in lst if t.confidence is not None]
            if not confs:
                comb = None
            elif p.combine == "noisy_or":
                comb = 1 - float(np.prod([1 - c for c in confs]))
            elif p.combine == "max":
                comb = max(confs)
            else:
                comb = float(np.mean(confs))
            table.append({"s": s, "p": pr, "o": o, "sources": sorted({t.source for t in lst if t.source}),
                          "n_assertions": len(lst), "combined_confidence": comb})
        kept = [r for r in table if r["combined_confidence"] is None or r["combined_confidence"] >= p.min_confidence]
        out = Out({"n_reified": n, "n_statements": len(table), "statements": kept, "n_kept": len(kept),
                   "combination": p.combine, "turtle": g.serialize(format="turtle")[:500_000]})
        if p.combine == "noisy_or":
            out.assumptions.append("Noisy-OR treats sources as independent; correlated sources inflate combined confidence.")
        return out


def _reify_into(g, statements: list[Triple], prefixes: dict[str, str], assert_base: bool = True) -> int:
    from rdflib import RDF, XSD, BNode, URIRef
    from rdflib import Literal as Lit

    n = 0
    # deterministic blank-node labels: rdflib's default ids are random, which made the serialized order of
    # reified statements differ between processes. Numbering continues after statements already in the graph.
    base = sum(1 for _ in g.subjects(RDF.type, RDF.Statement))
    for t in statements:
        s, pr, o = _expand(t.s, prefixes), _expand(t.p, prefixes), _object(t, prefixes)
        if assert_base:
            g.add((s, pr, o))
        st = BNode(f"stmt{base + n}")
        g.add((st, RDF.type, RDF.Statement))
        g.add((st, RDF.subject, s))
        g.add((st, RDF.predicate, pr))
        g.add((st, RDF.object, o))
        if t.source:
            g.add((st, URIRef(UCIP_NS + "source"), Lit(t.source)))
        if t.confidence is not None:
            g.add((st, URIRef(UCIP_NS + "confidence"), Lit(str(round(t.confidence, 12)), datatype=XSD.decimal)))
        n += 1
    return n
