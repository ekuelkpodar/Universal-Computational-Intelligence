"""Acceptance tests for the knowledge_graph engine.

Brief: version vocabularies and validate shape constraints; rebuild a named graph from the run bundle and
compare query results. build_graph and sparql_query accept named graphs (TriG / N-Quads); the other algorithms
work on one graph and refuse them. The bundle's RO-Crate metadata uses a remote JSON-LD @context, which the
engine (correctly) refuses; the bundle test therefore inlines a local context and rebuilds the default graph.
"""

import hashlib
import json
import re

import numpy as np
import pytest

rdflib = pytest.importorskip("rdflib")
pytest.importorskip("pyshacl")

from ucip.engines.knowledge_graph import UCIP_NS, UCIP_ONTOLOGY_TTL, UCIP_SHAPES_TTL  # noqa: E402

PFX = ("PREFIX ucip: <https://applied-insight.org/ucip#> PREFIX sh: <http://www.w3.org/ns/shacl#> "
       "PREFIX owl: <http://www.w3.org/2002/07/owl#> PREFIX schema: <https://schema.org/> ")


@pytest.mark.acceptance(engine="knowledge_graph", kind="reference",
                        reference="owl:versionInfo read by SPARQL equals the literal in the ontology text (regex); "
                                  "every sh:targetClass / sh:path in UCIP_SHAPES_TTL is declared in the ontology "
                                  "(independent rdflib traversal)")
def test_vocabulary_version_and_shapes_use_declared_terms(run):
    m = re.search(r'owl:versionInfo\s+"([^"]+)"', UCIP_ONTOLOGY_TTL)
    assert m and re.fullmatch(r"\d+\.\d+\.\d+", m.group(1))
    v = run("knowledge_graph", "sparql_query", include_ucip_ontology=True,
            query=PFX + "SELECT ?v WHERE { <https://applied-insight.org/ucip> a owl:Ontology ; owl:versionInfo ?v }").outputs
    assert [b["v"] for b in v["bindings"]] == [m.group(1)]

    # Terms the shapes rely on, but that the ontology does not declare as a class / property.
    q_cls = PFX + "SELECT DISTINCT ?c WHERE { ?s sh:targetClass ?c FILTER NOT EXISTS { ?c a owl:Class } }"
    q_prop = PFX + ("SELECT DISTINCT ?p WHERE { ?x sh:path ?p FILTER NOT EXISTS { { ?p a owl:ObjectProperty } UNION "
                    "{ ?p a owl:DatatypeProperty } } }")
    und_c = run("knowledge_graph", "sparql_query", rdf_text=UCIP_SHAPES_TTL, include_ucip_ontology=True, query=q_cls).outputs
    und_p = run("knowledge_graph", "sparql_query", rdf_text=UCIP_SHAPES_TTL, include_ucip_ontology=True, query=q_prop).outputs

    # Independent reference: plain rdflib graphs and Python set arithmetic.
    from rdflib import OWL, RDF, Graph, Namespace

    SH = Namespace("http://www.w3.org/ns/shacl#")
    ont = Graph().parse(data=UCIP_ONTOLOGY_TTL, format="turtle")
    shp = Graph().parse(data=UCIP_SHAPES_TTL, format="turtle")
    targets = set(shp.objects(None, SH.targetClass))
    paths = set(shp.objects(None, SH.path))
    declared_c = set(ont.subjects(RDF.type, OWL.Class))
    declared_p = set(ont.subjects(RDF.type, OWL.ObjectProperty)) | set(ont.subjects(RDF.type, OWL.DatatypeProperty))
    assert len(targets) == 5 and len(paths) >= 8
    assert und_c["n_results"] == len(targets - declared_c) == 0
    assert und_p["n_results"] == len(paths - declared_p) == 0


SHACL_CASES = """
@prefix ucip: <https://applied-insight.org/ucip#> .
@prefix ex: <https://applied-insight.org/ucip/data#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:sub rdfs:subClassOf ucip:Hypothesis .
ex:h_ok a ucip:Hypothesis ; ucip:status "proposed" .
ex:h_sub_ok a ex:sub ; ucip:status "contradicted" .
ex:h_sub_bad a ex:sub .
ex:h_none a ucip:Hypothesis .
ex:h_two a ucip:Hypothesis ; ucip:status "proposed", "untested" .
ex:h_word a ucip:Hypothesis ; ucip:status "maybe" .
ex:h_iri a ucip:Hypothesis ; ucip:status ex:proposed .
ex:p1 a ucip:Passage .
ex:c_ok a ucip:Claim ; ucip:text "x" ; ucip:GROUNDED_IN ex:p1 .
ex:c_input a ucip:Claim ; ucip:text "y" ; ucip:USED_INPUT ex:d1 .
ex:c_ungrounded a ucip:Claim ; ucip:text "z" .
ex:c_notext a ucip:Claim ; ucip:GROUNDED_IN ex:p1 .
ex:sv_ok a ucip:SourceVersion ; ucip:versionLabel "v1" ; ucip:correctionStatus "retracted" .
ex:sv_badstatus a ucip:SourceVersion ; ucip:versionLabel "v2" ; ucip:correctionStatus "fixed" .
ex:sv_nolabel a ucip:SourceVersion ; ucip:correctionStatus "none" .
ex:a_ok a ucip:ApprovalRecord ; ucip:decision "deny" ; ucip:APPROVES ex:job1 .
ex:a_maybe a ucip:ApprovalRecord ; ucip:decision "maybe" ; ucip:APPROVES ex:job1 .
ex:a_nothing a ucip:ApprovalRecord ; ucip:decision "approve" .
ex:e_ok0 a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h_ok ; ucip:confidence 0.0 .
ex:e_ok1 a ucip:Evidence ; ucip:CONTRADICTS_HYPOTHESIS ex:h_ok ; ucip:confidence 1.0 .
ex:e_noconf a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h_ok .
ex:e_high a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h_ok ; ucip:confidence 1.5 .
ex:e_neg a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h_ok ; ucip:confidence -0.1 .
ex:e_int a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h_ok ; ucip:confidence 1 .
ex:e_str a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h_ok ; ucip:confidence "0.5" .
ex:e_two a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h_ok ; ucip:confidence 0.2, 0.3 .
ex:e_orphan a ucip:Evidence ; ucip:confidence 0.5 .
""".replace("@prefix xsd:", "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n@prefix xsd:")


@pytest.mark.acceptance(engine="knowledge_graph", kind="reference",
                        reference="one minimal violating node per SHACL constraint (minCount, maxCount, nodeKind, sh:in, "
                                  "sh:or, datatype, min/maxInclusive) built by hand; expected violator set known by "
                                  "construction, including subclass targets (with and without RDFS inference) and the 0/1 bounds")
def test_shape_constraints_flag_exactly_the_constructed_violators(run):
    r = run("knowledge_graph", "shacl_validate", rdf_text=SHACL_CASES, inference="rdfs").outputs
    # Expected SHACL constraint components per focus node, by construction (SHACL 1.0 sec. 4):
    # an IRI status fails both sh:nodeKind Literal and sh:in (the list holds literals only); a string confidence
    # fails sh:datatype and is incomparable with the numeric bounds, so min/maxInclusive also report it.
    expect = {
        "ex:h_sub_bad": {"MinCount"}, "ex:h_none": {"MinCount"}, "ex:h_two": {"MaxCount"}, "ex:h_word": {"In"},
        "ex:h_iri": {"NodeKind", "In"},
        "ex:c_ungrounded": {"Or"}, "ex:c_notext": {"MinCount"},
        "ex:sv_badstatus": {"In"}, "ex:sv_nolabel": {"MinCount"},
        "ex:a_maybe": {"In"}, "ex:a_nothing": {"MinCount"},
        "ex:e_high": {"MaxInclusive"}, "ex:e_neg": {"MinInclusive"},
        "ex:e_int": {"Datatype"},  # sh:datatype is exact: xsd:integer is not xsd:decimal
        "ex:e_str": {"Datatype", "MinInclusive", "MaxInclusive"}, "ex:e_two": {"MaxCount"}, "ex:e_orphan": {"Or"},
    }
    expected = set(expect)
    assert r["conforms"] is False
    assert set(r["violating_nodes"]) == expected
    got: dict = {}
    for res in r["results"]:
        assert res["severity"] == "sh:Violation"
        comp = res["constraint"].removeprefix("sh:").removesuffix("ConstraintComponent")
        got.setdefault(res["focus_node"], []).append(comp)
    assert {k: sorted(v) for k, v in got.items()} == {k: sorted(v) for k, v in expect.items()}
    # Metamorphic: SHACL class targets already follow rdfs:subClassOf* in the data graph ("SHACL instance",
    # SHACL 1.0 sec. 3.2), so switching RDFS inference off must not change the violator set.
    r0 = run("knowledge_graph", "shacl_validate", rdf_text=SHACL_CASES, inference="none").outputs
    assert set(r0["violating_nodes"]) == expected


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    pd = pytest.importorskip("pandas")
    from ucip.discovery.pipeline import InvestigationRequest
    from ucip.engines.scientific_discovery import lotka_volterra_data
    from ucip.evidence.bundle import export_bundle
    from ucip.runtime.platform import Platform
    from ucip.runtime.store import Store

    plat = Platform(store=Store(tmp_path_factory.mktemp("kgstore")), isolation="thread", max_workers=2)
    t = np.linspace(0, 12, 241)
    X = lotka_volterra_data(t)
    ds = plat.datasets.register_dataframe(pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1]}), name="lv", owner="alice",
                                          license="CC0-1.0")
    rec = plat.discovery.create(InvestigationRequest(question="What governs the populations?", dataset_id=ds["id"]),
                                owner="alice")
    res = plat.discovery.run(rec["id"])
    assert res["status"] == "succeeded", res.get("error")
    out = tmp_path_factory.mktemp("bundle") / "b"
    summary = export_bundle(plat, rec["id"], out)
    return out, summary


@pytest.mark.acceptance(engine="knowledge_graph", kind="reference",
                        reference="graph rebuilt from the bundle's RO-Crate metadata: SPARQL CreateAction names and "
                                  "File sha256 values equal the JSON entities and hashlib digests of the files on disk; "
                                  "an N-Triples round-trip of the rebuilt graph returns identical query results")
def test_rebuild_graph_from_run_bundle_and_compare_queries(run, bundle_dir):
    root, summary = bundle_dir
    crate = json.loads((root / "ro-crate-metadata.json").read_text())
    # The real crate refers to the remote RO-Crate context; the engine refuses remote contexts (no network).
    refused = run("knowledge_graph", "build_graph", expect_success=False, rdf_text=json.dumps(crate), rdf_format="json-ld")
    assert refused.status.value == "failed" and any("remote JSON-LD @context" in e for e in refused.errors)
    crate["@context"] = {"@vocab": "https://schema.org/", "ucip": UCIP_NS}  # local stand-in for the remote context
    text = json.dumps(crate)

    q_act = PFX + "SELECT ?a ?name WHERE { ?a a schema:CreateAction ; schema:name ?name } ORDER BY ?a"
    q_file = PFX + "SELECT ?f ?sha WHERE { ?f a schema:File ; schema:sha256 ?sha } ORDER BY ?f"
    acts = run("knowledge_graph", "sparql_query", rdf_text=text, rdf_format="json-ld", query=q_act).outputs
    files = run("knowledge_graph", "sparql_query", rdf_text=text, rdf_format="json-ld", query=q_file).outputs

    ref_names = sorted(e["name"] for e in crate["@graph"] if e.get("@type") == "CreateAction")
    assert len(ref_names) == summary["n_jobs"] + 1  # every job plus the investigation itself
    assert sorted(b["name"] for b in acts["bindings"]) == ref_names

    base = "<urn:ucip:input/"
    got = {b["f"].removeprefix(base).removesuffix(">"): b["sha"] for b in files["bindings"]}
    on_disk = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in root.rglob("*") if p.is_file()}
    on_disk.pop("ro-crate-metadata.json")
    on_disk.pop("MANIFEST.sha256")
    assert got == on_disk and len(got) == summary["n_files"] - 2

    # Rebuild: serialize the graph, load the serialization as a fresh graph and re-run the same queries.
    nt = run("knowledge_graph", "build_graph", rdf_text=text, rdf_format="json-ld", serialize_format="nt",
             max_serialized_chars=2_000_000).outputs
    assert nt["serialized_truncated"] is False
    for q, ref in ((q_act, acts), (q_file, files)):
        again = run("knowledge_graph", "sparql_query", rdf_text=nt["serialized"], rdf_format="nt", query=q).outputs
        assert again["bindings"] == ref["bindings"]


@pytest.mark.acceptance(engine="knowledge_graph", kind="edge",
                        reference="algorithms that work on one graph refuse named-graph input rather than merge "
                                  "it; malformed shapes and an empty graph give a clear error / flagged check")
def test_named_graph_format_and_degenerate_inputs(run):
    trig = "@prefix ex: <https://applied-insight.org/ucip/data#> . ex:g1 { ex:a ex:p ex:b . }"
    r = run("knowledge_graph", "infer", expect_success=False, rdf_text=trig, rdf_format="trig")
    assert r.status.value == "failed" and any("named graphs" in e and "merge" in e for e in r.errors)

    bad_shapes = run("knowledge_graph", "shacl_validate", expect_success=False, rdf_text=SHACL_CASES,
                     shapes_text="ucip:Shape a sh:NodeShape ; this is not turtle")
    assert bad_shapes.status.value == "failed" and any("could not parse shapes" in e for e in bad_shapes.errors)

    empty = run("knowledge_graph", "build_graph")
    assert empty.outputs["n_triples"] == 0
    chk = {c["name"]: c for c in empty.validation.checks}
    assert chk["non_empty_graph"]["passed"] is False and chk["non_empty_graph"]["severity"] == "warning"

    # An empty data graph trivially conforms to every shape (no focus nodes): documented closed-world behaviour.
    ok = run("knowledge_graph", "shacl_validate").outputs
    assert ok["conforms"] is True and ok["n_violations"] == 0


NAMED = """@prefix ex: <https://applied-insight.org/ucip/data#> .
ex:a ex:p ex:z .
ex:g1 { ex:a ex:p ex:b . ex:b ex:p ex:c . }
ex:g2 { ex:a ex:p ex:d . }"""


@pytest.mark.acceptance(engine="knowledge_graph", kind="metamorphic",
                        reference="SPARQL 1.1 dataset semantics: the default graph is the unnamed graph and GRAPH ?g "
                                  "reaches each named graph; a TriG -> N-Quads -> TriG round trip keeps every quad "
                                  "and every graph name")
def test_named_graphs_round_trip_and_query(run):
    b = run("knowledge_graph", "build_graph", rdf_text=NAMED, rdf_format="trig", serialize_format="nquads").outputs
    g1, g2 = "https://applied-insight.org/ucip/data#g1", "https://applied-insight.org/ucip/data#g2"
    assert b["named_graphs"] == {g1: 2, g2: 1} and b["default_graph_triples"] == 1 and b["n_quads"] == 4
    back = run("knowledge_graph", "build_graph", rdf_text=b["serialized"], rdf_format="nquads",
               serialize_format="trig").outputs
    assert (back["named_graphs"], back["default_graph_triples"]) == (b["named_graphs"], 1)
    again = run("knowledge_graph", "build_graph", rdf_text=back["serialized"], rdf_format="trig",
                serialize_format="nquads").outputs
    assert sorted(again["serialized"].splitlines()) == sorted(b["serialized"].splitlines())

    pre = "PREFIX ex: <https://applied-insight.org/ucip/data#> "
    per = run("knowledge_graph", "sparql_query", rdf_text=NAMED, rdf_format="trig",
              query=pre + "SELECT ?g ?o WHERE { GRAPH ?g { ex:a ex:p ?o } } ORDER BY ?g").outputs
    assert per["bindings"] == [{"g": "ex:g1", "o": "ex:b"}, {"g": "ex:g2", "o": "ex:d"}]
    dflt = run("knowledge_graph", "sparql_query", rdf_text=NAMED, rdf_format="trig",
               query=pre + "SELECT ?o WHERE { ex:a ex:p ?o }").outputs
    assert dflt["bindings"] == [{"o": "ex:z"}]  # the default graph only, not the union
    # refusals instead of silently dropping graph names
    for kw, msg in (({"serialize_format": "turtle"}, "drop"), ({"serialize_format": "trig", "reify_provenance": True},
                                                                "reify_provenance")):
        r = run("knowledge_graph", "build_graph", expect_success=False, rdf_text=NAMED, rdf_format="trig", **kw)
        assert r.status.value == "failed" and any(msg in e for e in r.errors), r.errors
    r = run("knowledge_graph", "sparql_query", expect_success=False, rdf_text=NAMED, rdf_format="trig",
            inference="rdfs", query=pre + "ASK { ?s ?p ?o }")
    assert r.status.value == "failed" and any("inference over named graphs" in e for e in r.errors)


@pytest.mark.acceptance(engine="knowledge_graph", kind="edge",
                        reference="OWL 2 structural specification, section 3.1: at most one version IRI, and only on an "
                                  "ontology with an IRI; priorVersion / backwardCompatibleWith / incompatibleWith name "
                                  "other versions; a version number in the version IRI must agree with owl:versionInfo; "
                                  "the built-in UCIP ontology declares a version IRI matching its versionInfo")
def test_ontology_version_iri_and_prior_version_checks(run):
    ttl = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
<http://ex.org/o> a owl:Ontology ; owl:versionIRI <http://ex.org/o/2.1.0> ; owl:versionInfo "2.1.0" ;
  owl:priorVersion <http://ex.org/o/2.0.0> ; owl:backwardCompatibleWith <http://ex.org/o/2.0.0> .
<http://ex.org/bad> a owl:Ontology ; owl:versionIRI <http://ex.org/bad/1.2> , <http://ex.org/bad/1.3> ;
  owl:priorVersion <http://ex.org/bad> ; owl:incompatibleWith <http://ex.org/bad/1.0> ;
  owl:backwardCompatibleWith <http://ex.org/bad/1.0> .
<http://ex.org/mis> a owl:Ontology ; owl:versionIRI <http://ex.org/mis/3.0.1> ; owl:versionInfo "3.0.0" .
[] a owl:Ontology ; owl:versionIRI <http://ex.org/anon/1.0> .
<http://ex.org/nov> a owl:Ontology ; owl:versionInfo "1.0" .
"""
    r = run("knowledge_graph", "ontology_summary", rdf_text=ttl)
    by = {o["iri"]: o for o in r.outputs["ontologies"]}
    good = by["http://ex.org/o"]
    assert good["version_iri"] == "http://ex.org/o/2.1.0" and good["prior_version"] == ["http://ex.org/o/2.0.0"]
    assert good["backward_compatible_with"] == ["http://ex.org/o/2.0.0"] and good["problems"] == []
    bad = " | ".join(by["http://ex.org/bad"]["problems"])
    assert "at most one" in bad and "points to this ontology itself" in bad and "both backward compatible" in bad
    assert by["http://ex.org/mis"]["problems"] == ["version IRI says 3.0.1 but owl:versionInfo says 3.0.0"]
    assert "without an IRI" in by[None]["problems"][0]
    assert by["http://ex.org/nov"]["problems"] == [] and any("nov declares no owl:versionIRI" in w for w in r.warnings)
    checks = {c["name"]: c["passed"] for c in r.validation.checks}
    assert checks["ontology_header:http://ex.org/o"] and not checks["ontology_header:http://ex.org/bad"]

    ucip = run("knowledge_graph", "ontology_summary")
    (o,) = ucip.outputs["ontologies"]
    assert o["iri"] == UCIP_NS.rstrip("#") and o["problems"] == []
    assert o["version_iri"].endswith("/" + o["version_info"][0])  # the pinned IRI and versionInfo agree
    assert not any("versionIRI" in w for w in ucip.warnings)
