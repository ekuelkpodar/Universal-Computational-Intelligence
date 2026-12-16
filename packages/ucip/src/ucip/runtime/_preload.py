"""Imported once by the forkserver so that isolated workers start with a warm engine registry."""

from ucip.core.registry import get_registry

get_registry()
