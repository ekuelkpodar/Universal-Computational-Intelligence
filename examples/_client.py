"""Shared helper for the examples: local in-process platform, or a remote server if UCIP_URL is set."""

import os
import tempfile

from ucip.sdk import UCIP


def client() -> UCIP:
    url = os.environ.get("UCIP_URL")
    if url:
        return UCIP.connect(url, api_key=os.environ.get("UCIP_API_KEY"))
    return UCIP.local(home=os.environ.get("UCIP_HOME") or tempfile.mkdtemp(prefix="ucip-example-"), isolation="thread")
