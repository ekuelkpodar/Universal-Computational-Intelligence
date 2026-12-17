"""ASGI entry point: `uvicorn apps.api.main:app` or `ucip serve`."""

from ucip.api.app import create_app

app = create_app()
