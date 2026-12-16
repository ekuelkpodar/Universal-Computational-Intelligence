"""Core abstractions: schemas, engine interface, registry, system representations."""

from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.registry import EngineRegistry, get_registry
from ucip.core.schemas import (
    EngineMetadata,
    EngineRequest,
    EngineResult,
    ExecutionContext,
    ExecutionStatus,
    ImplementationStatus,
    UncertaintyEstimate,
)

__all__ = ["Engine", "Inputs", "Out", "algorithm", "EngineRegistry", "get_registry", "EngineMetadata",
           "EngineRequest", "EngineResult", "ExecutionContext", "ExecutionStatus", "ImplementationStatus",
           "UncertaintyEstimate"]
