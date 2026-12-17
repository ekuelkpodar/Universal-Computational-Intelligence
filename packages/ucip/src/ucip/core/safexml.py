"""The one place UCIP parses untrusted XML.

Every XML document that comes from outside the platform (dataset uploads such as GraphML, GEXF and
RDF/XML; RDF/XML engine inputs; XMILE models) goes through :func:`check_xml` or :func:`parse_xml`.
Both use ``defusedxml`` with DTDs forbidden. A document with no DTD cannot declare entities, so entity
expansion ("billion laughs"), external entity reads (XXE) and external DTD fetches are impossible. That
makes the document safe to hand to another parser afterwards (networkx, rdflib), which is how
:func:`check_xml` is used.

XML the platform generates itself (for example SVG produced by the visualization engine) does not
need this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DET

from ucip.core.errors import InputValidationError

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element

MAX_XML_BYTES = 200 * 1024 * 1024


def _as_bytes(data: bytes | str) -> bytes:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if len(raw) > MAX_XML_BYTES:
        raise InputValidationError(f"XML document exceeds {MAX_XML_BYTES // (1024 * 1024)} MB")
    return raw


def parse_xml(data: bytes | str, *, what: str = "XML document") -> Element:
    """Parse untrusted XML into an ElementTree element. DTDs, entities and external references are rejected."""
    raw = _as_bytes(data)
    try:
        return DET.fromstring(raw, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise InputValidationError(f"{what} rejected: DTD, entity or external reference declarations are not "
                                   f"accepted ({type(exc).__name__})") from None
    except DET.ParseError as exc:
        raise InputValidationError(f"{what} is not well-formed XML: {exc}") from None


def check_xml(data: bytes | str, *, what: str = "XML document") -> bytes:
    """Validate untrusted XML (well-formed, no DTD) and return its bytes for a downstream parser."""
    raw = _as_bytes(data)
    parse_xml(raw, what=what)
    return raw
