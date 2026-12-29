import pytest
from ucip.engines.knowledge_graph import (
    UCIP_ONTOLOGY_TTL,
    UCIP_SHAPES_TTL,
    jaro_winkler,
    levenshtein,
    parse_pattern,
)

DATA = """
@prefix ucip: <https://applied-insight.org/ucip#> .
@prefix ex: <https://applied-insight.org/ucip/data#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:CausalHypothesis rdfs:subClassOf ucip:Hypothesis .
ex:h1 a ex:CausalHypothesis ; ucip:status "proposed" ; rdfs:label "smoking causes cancer" .
ex:h2 a ucip:Hypothesis ; ucip:status "maybe" .
ex:e1 a ucip:Evidence ; ucip:SUPPORTS_HYPOTHESIS ex:h1 .
ex:e2 a ucip:Evidence .
ex:m1 a ucip:Model .
"""


def test_benchmark_sparql_over_subclass_closure(run):
    q = "PREFIX ucip: <https://applied-insight.org/ucip#> SELECT ?h WHERE { ?h a ucip:Hypothesis } ORDER BY ?h"
    plain = run("knowledge_graph", "sparql_query", rdf_text=DATA, query=q, include_ucip_ontology=True)
    assert [r["h"] for r in plain.outputs["bindings"]] == ["ex:h2"]
    inferred = run("knowledge_graph", "sparql_query", rdf_text=DATA, query=q, include_ucip_ontology=True, inference="rdfs")
    assert [r["h"] for r in inferred.outputs["bindings"]] == ["ex:h1", "ex:h2"]
    # Equation is a Concept via the UCIP ontology
    ask = run("knowledge_graph", "sparql_query", rdf_text=DATA, include_ucip_ontology=True, inference="rdfs",
              query="PREFIX ucip: <https://applied-insight.org/ucip#> ASK { ucip:Hypothesis rdfs:subClassOf ucip:Concept }")
    assert ask.outputs["answer"] is True


def test_benchmark_shacl_detects_violations(run):
    r = run("knowledge_graph", "shacl_validate", rdf_text=DATA)
    assert r.outputs["conforms"] is False
    bad = set(r.outputs["violating_nodes"])
    assert "ex:h2" in bad and "ex:e2" in bad          # invalid status, evidence without hypothesis
    assert "ex:h1" not in bad
    assert "ex:e1" not in bad
    ok = run("knowledge_graph", "shacl_validate", rdf_text=DATA.replace('"maybe"', '"untested"').replace(
        "ex:e2 a ucip:Evidence .", "ex:e2 a ucip:Evidence ; ucip:CONTRADICTS_HYPOTHESIS ex:h2 ."))
    assert ok.outputs["conforms"] is True and ok.outputs["n_violations"] == 0


def test_constants_parse(run):
    r = run("knowledge_graph", "build_graph", rdf_text=UCIP_ONTOLOGY_TTL)
    assert r.outputs["class_counts"]["owl:Class"] == 20  # 10 core classes + 10 from the 0.2.0 evidence extension
    assert run("knowledge_graph", "build_graph", rdf_text=UCIP_SHAPES_TTL).outputs["n_triples"] > 10
    o = run("knowledge_graph", "ontology_summary").outputs
    names = {c["iri"] for c in o["classes"]}
    assert {"ucip:Hypothesis", "ucip:Evidence", "ucip:Domain"} <= names
    assert {"ucip:Theory", "ucip:Variable", "ucip:Constraint", "ucip:Observation", "ucip:Claim", "ucip:Intervention",
            "ucip:ApprovalRecord", "ucip:Source", "ucip:SourceVersion", "ucip:Passage"} <= names
    props = {pp["iri"]: pp for pp in o["properties"]}
    assert "ucip:SUPPORTS_HYPOTHESIS" in props and props["ucip:SUPPORTS_HYPOTHESIS"]["range"] == ["ucip:Hypothesis"]
    assert "TransitiveProperty" in props["ucip:DERIVED_FROM"]["characteristics"]
    concept = next(t for t in o["hierarchy"] if t["class"] == "ucip:Concept")
    assert {c["class"] for c in concept["children"]} >= {"ucip:Equation", "ucip:Hypothesis"}


def test_json_triples_reification_and_inference(run):
    triples = [{"s": "ucip:sindy", "p": "a", "o": "ucip:Algorithm"},
               {"s": "x", "p": "ucip:DERIVED_FROM", "o": "y", "source": "paper:1", "confidence": 0.8},
               {"s": "y", "p": "ucip:DERIVED_FROM", "o": "z"},
               {"s": "x", "p": "rdfs:label", "o": "model x", "lang": "en"},
               {"s": "x", "p": "ucip:HAS_PARAMETER", "o": 3.5}]
    r = run("knowledge_graph", "build_graph", triples=triples, reify_provenance=True)
    assert r.outputs["reified_statements"] == 1 and "rdf:Statement" in r.outputs["serialized"]
    inf = run("knowledge_graph", "sparql_query", triples=triples, include_ucip_ontology=True, inference="owlrl",
              query="PREFIX ucip: <https://applied-insight.org/ucip#> PREFIX ex: <https://applied-insight.org/ucip/data#> "
                    "ASK { ex:x ucip:DERIVED_FROM ex:z }")
    assert inf.outputs["answer"] is True  # transitivity via OWL-RL
    i2 = run("knowledge_graph", "infer", triples=triples, include_ucip_ontology=True, semantics="rdfs")
    assert i2.outputs["inferred_triples"] > 0
    rs = run("knowledge_graph", "reify_statements", statements=[
        {"s": "a", "p": "ucip:SUPPORTS_HYPOTHESIS", "o": "h", "source": "s1", "confidence": 0.5},
        {"s": "a", "p": "ucip:SUPPORTS_HYPOTHESIS", "o": "h", "source": "s2", "confidence": 0.5},
        {"s": "b", "p": "ucip:SUPPORTS_HYPOTHESIS", "o": "h", "source": "s3", "confidence": 0.1}], min_confidence=0.5)
    assert rs.outputs["n_kept"] == 1 and abs(rs.outputs["statements"][0]["combined_confidence"] - 0.75) < 1e-12


def test_unsafe_inputs_rejected(run):
    for q in ["INSERT DATA { <urn:a> <urn:b> <urn:c> }", "SELECT * WHERE { SERVICE <http://x.org/sparql> { ?s ?p ?o } }",
              "SELECT * FROM <http://example.org/g> WHERE { ?s ?p ?o }"]:
        r = run("knowledge_graph", "sparql_query", expect_success=False, rdf_text=DATA, query=q)
        assert r.status.value == "failed"
    ok = run("knowledge_graph", "sparql_query", rdf_text=DATA,
             query='SELECT ?from WHERE { ?from ?p "insert delete" }')
    assert ok.outputs["n_results"] == 0
    r = run("knowledge_graph", "build_graph", expect_success=False, rdf_format="json-ld",
            rdf_text='{"@context": "http://schema.org/", "@id": "urn:x", "name": "y"}')
    assert "remote" in r.errors[0]
    r = run("knowledge_graph", "build_graph", expect_success=False, rdf_text="this is not turtle")
    assert r.status.value == "failed"
    r = run("knowledge_graph", "build_graph", expect_success=False, triples=[{"s": "a b<", "p": "x:y", "o": "c"}])
    assert r.status.value == "failed"


def test_property_graph_pattern(run):
    nodes = [{"id": "ada", "labels": ["Person"], "properties": {"name": "Ada", "age": 36}},
             {"id": "bob", "labels": ["Person"], "properties": {"name": "Bob", "age": 25}},
             {"id": "p1", "labels": ["Project"], "properties": {"name": "Engine"}},
             {"id": "p2", "labels": ["Project"], "properties": {"name": "Loom"}},
             {"id": "org", "labels": ["Org"], "properties": {"name": "Lab"}}]
    edges = [{"source": "ada", "target": "p1", "type": "WORKS_ON", "properties": {"since": 2020}},
             {"source": "bob", "target": "p1", "type": "WORKS_ON", "properties": {"since": 2022}},
             {"source": "bob", "target": "p2", "type": "WORKS_ON"},
             {"source": "p1", "target": "org", "type": "OWNED_BY"}]
    r = run("knowledge_graph", "property_graph_match", nodes=nodes, edges=edges,
            pattern="(a:Person)-[:WORKS_ON]->(p:Project {name: 'Engine'})")
    assert sorted(m["a"] for m in r.outputs["matches"]) == ["ada", "bob"]
    r = run("knowledge_graph", "property_graph_match", nodes=nodes, edges=edges,
            pattern="(a:Person)-[w:WORKS_ON]->(p:Project)-[:OWNED_BY]->(o:Org)",
            where=[{"var": "a", "property": "age", "op": ">", "value": 30}])
    assert r.outputs["n_matches"] == 1 and r.outputs["matches"][0]["a"] == "ada" and r.outputs["matches"][0]["w"]["properties"]["since"] == 2020
    r = run("knowledge_graph", "property_graph_match", nodes=nodes, edges=edges, pattern="(p:Project)<-[:WORKS_ON]-(x)")
    assert r.outputs["n_matches"] == 3
    nspec, rspec = parse_pattern("(a)-[:R|S]-(b {k: 1.5, z: true})")
    assert rspec[0]["types"] == ["R", "S"] and nspec[1]["props"] == {"k": 1.5, "z": True}
    bad = run("knowledge_graph", "property_graph_match", expect_success=False, nodes=nodes, edges=edges, pattern="MATCH (a) DELETE a")
    assert bad.status.value == "failed"


def test_entity_resolution():
    assert levenshtein("kitten", "sitting") == 3
    assert abs(jaro_winkler("MARTHA", "MARHTA") - 0.9611) < 1e-3
    assert abs(jaro_winkler("DIXON", "DICKSONX") - 0.8133) < 1e-3


def test_entity_resolution_clusters(run):
    recs = [{"id": "1", "name": "Albert Einstein"}, {"id": "2", "name": "Einstein, Albert"},
            {"id": "3", "name": "Albert Einstien"}, {"id": "4", "name": "Niels Bohr"}, {"id": "5", "name": "Niels  Bohr."},
            {"id": "6", "name": "Marie Curie"}]
    r = run("knowledge_graph", "entity_resolution", records=recs, threshold=0.9, blocking="token",
            ground_truth={"1": "E", "2": "E", "3": "E", "4": "B", "5": "B", "6": "C"})
    clusters = [set(c) for c in r.outputs["clusters"]]
    assert {"4", "5"} in clusters and {"6"} in clusters and {"1", "3"} <= next(c for c in clusters if "1" in c)
    assert r.outputs["evaluation"]["pairwise_precision"] == 1.0


def test_extraction(run):
    text = "The SINDy algorithm uses sparse regression. Lotka Volterra Model is analyzed by SINDy."
    r = run("knowledge_graph", "extract_entities_relations", text=text,
            dictionary={"SINDy": "Algorithm", "sparse regression": "Algorithm", "Lotka Volterra Model": "Model"},
            relations=[{"predicate": "USES_ALGORITHM", "triggers": ["uses"]}])
    rel = r.outputs["relations"]
    assert len(rel) == 1 and rel[0]["subject"] == "SINDy" and rel[0]["object"] == "sparse regression"
    assert r.outputs["label"] == "heuristic_candidates"


def _kg():
    tr = []
    for i in range(40):
        c = i % 4
        tr.append((f"p{i}", "lives_in", f"city{c}"))
        tr.append((f"p{i}", "neighbor_of", f"p{(i + 4) % 40}"))
    for c in range(4):
        tr.append((f"city{c}", "in_country", f"country{c % 2}"))
    return tr


def test_transe_link_prediction_reproducible(run):
    kg = _kg()
    r1 = run("knowledge_graph", "transe_link_prediction", seed=3, triples=kg, dim=16, epochs=150, test_fraction=0.1,
             predict=[["p1", "lives_in"]])
    r2 = run("knowledge_graph", "transe_link_prediction", seed=3, triples=kg, dim=16, epochs=150, test_fraction=0.1)
    assert r1.outputs["mrr"] == r2.outputs["mrr"]
    assert r1.outputs["mrr"] > 3 * r1.outputs["random_baseline_mrr"]
    assert r1.outputs["predictions"][0]["candidates"][0]["tail"] == "city1"


def test_semantic_search_and_retrieval(run):
    docs = [{"id": "a", "label": "Lotka-Volterra model", "description": "predator prey population dynamics"},
            {"id": "b", "label": "Lorenz system", "description": "chaotic atmospheric convection"},
            {"id": "c", "label": "SIR model", "description": "epidemic dynamics of infection"}]
    r = run("knowledge_graph", "semantic_search", query="predator prey dynamics", documents=docs)
    assert r.outputs["results"][0]["id"] == "a"
    triples = [{"s": "LotkaVolterra", "p": "rdfs:label", "o": "Lotka Volterra predator prey model", "literal": True},
               {"s": "LotkaVolterra", "p": "ucip:APPLIES_TO_DOMAIN", "o": "Ecology", "source": "doi:10/x", "confidence": 0.9},
               {"s": "Ecology", "p": "ucip:DEPENDS_ON", "o": "Biology"},
               {"s": "Lorenz", "p": "ucip:APPLIES_TO_DOMAIN", "o": "Meteorology"}]
    g = run("knowledge_graph", "build_graph", triples=triples, reify_provenance=True).outputs["serialized"]
    r = run("knowledge_graph", "graph_retrieve", rdf_text=g, query="predator prey", seeds=1, hops=1)
    assert r.outputs["seeds"][0]["id"].endswith("LotkaVolterra")
    ct = r.outputs["context_triples"]
    assert any(t["o"] == "ex:Ecology" and t["provenance"] and t["provenance"][0]["source"] == "doi:10/x" for t in ct)
    assert not any("Meteorology" in t["o"] for t in ct) and not any("Biology" in t["o"] for t in ct)
    r2 = run("knowledge_graph", "graph_retrieve", rdf_text=g, query="predator prey", seeds=1, hops=2)
    assert any("Biology" in t["o"] for t in r2.outputs["context_triples"])


@pytest.mark.parametrize("name", ["build_graph", "sparql_query", "shacl_validate", "transe_link_prediction"])
def test_metadata(registry, name):
    md = registry.get("knowledge_graph").describe()
    assert any(a.id == name and a.available for a in md.algorithms)
