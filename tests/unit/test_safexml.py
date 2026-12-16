"""Untrusted XML is rejected at every entry point when it carries a DTD (XXE, billion laughs, external DTD)."""

import pytest
from ucip.core.errors import InputValidationError
from ucip.core.registry import get_registry
from ucip.core.safexml import check_xml, parse_xml
from ucip.core.schemas import EngineRequest, ExecutionContext
from ucip.runtime.datasets import DatasetRegistry
from ucip.runtime.store import Store

XXE = """<?xml version="1.0"?>
<!DOCTYPE g [<!ENTITY x SYSTEM "file:///etc/passwd">]>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"><graph edgedefault="undirected">
<node id="&x;"/></graph></graphml>"""

LAUGHS = """<?xml version="1.0"?>
<!DOCTYPE l [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;"><!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">]>
<l>&c;</l>"""

EXTERNAL_DTD = """<?xml version="1.0"?>
<!DOCTYPE g SYSTEM "http://example.invalid/evil.dtd"><g/>"""

GRAPHML = """<?xml version="1.0"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"><graph edgedefault="undirected">
<node id="a"/><node id="b"/><edge source="a" target="b"/></graph></graphml>"""

RDFXML_XXE = """<?xml version="1.0"?>
<!DOCTYPE rdf:RDF [<!ENTITY x SYSTEM "file:///etc/passwd">]>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:ex="http://example.org/">
<rdf:Description rdf:about="http://example.org/a"><ex:p>&x;</ex:p></rdf:Description></rdf:RDF>"""


@pytest.mark.parametrize("doc", [XXE, LAUGHS, EXTERNAL_DTD])
def test_dtd_documents_rejected(doc):
    with pytest.raises(InputValidationError, match="rejected"):
        parse_xml(doc)
    with pytest.raises(InputValidationError):
        check_xml(doc.encode("utf-16"))  # encoding tricks do not get past the parser


def test_well_formed_xml_accepted_and_malformed_reported():
    assert parse_xml(GRAPHML).tag.endswith("graphml")
    with pytest.raises(InputValidationError, match="not well-formed"):
        parse_xml("<a><b></a>")


@pytest.fixture()
def datasets(tmp_path):
    return DatasetRegistry(Store(tmp_path))


def test_graphml_upload(datasets):
    ok = datasets.register_bytes(GRAPHML.encode(), "g.graphml")
    assert ok["profile"]["n_nodes"] == 2
    for doc in (XXE, LAUGHS):
        with pytest.raises(InputValidationError):
            datasets.register_bytes(doc.encode(), "evil.graphml")
    with pytest.raises(InputValidationError):
        datasets.register_bytes(XXE.replace("graphml", "gexf").encode(), "evil.gexf")


def test_rdfxml_upload_and_engine_input(datasets):
    with pytest.raises(InputValidationError):
        datasets.register_bytes(RDFXML_XXE.encode(), "evil.rdf", fmt="rdfxml")
    eng = get_registry().get("knowledge_graph")
    inputs = {"rdf_text": RDFXML_XXE, "rdf_format": "xml"}
    res = eng.execute(EngineRequest(engine_id="knowledge_graph", algorithm_id="build_graph", inputs=inputs), ExecutionContext())
    assert res.status.value == "failed" and "rejected" in " ".join(res.errors)
    assert "root:" not in res.model_dump_json()  # nothing from /etc/passwd leaked


def test_xmile_import_rejects_dtd():
    eng = get_registry().get("system_dynamics")
    xml = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><xmile>&e;</xmile>'
    res = eng.execute(EngineRequest(engine_id="system_dynamics", algorithm_id="import_xmile", inputs={"xml": xml}),
                      ExecutionContext())
    assert res.status.value == "failed" and "rejected" in " ".join(res.errors)
