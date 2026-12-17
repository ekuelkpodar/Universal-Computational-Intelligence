"""Engine registry: discovery, metadata, capability search and algorithm selection support.

Built-in engines are discovered by importing every module in :mod:`ucip.engines` and
collecting :class:`Engine` subclasses. Third-party engines register through the Python entry
point group ``ucip.engines`` (``name = "pkg.module:EngineClass"``) and need no core change.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import threading
from importlib import metadata
from typing import Any

from ucip.core.engine import Engine
from ucip.core.errors import EngineNotFoundError
from ucip.core.schemas import EngineMetadata

log = logging.getLogger(__name__)
ENTRY_POINT_GROUP = "ucip.engines"


class EngineRegistry:
    def __init__(self) -> None:
        self._engines: dict[str, Engine] = {}
        self._load_errors: dict[str, str] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ registration
    def register(self, engine: Engine | type[Engine], *, replace: bool = False) -> Engine:
        inst = engine() if isinstance(engine, type) else engine
        with self._lock:
            if inst.id in self._engines and not replace:
                raise ValueError(f"engine '{inst.id}' already registered")
            self._engines[inst.id] = inst
        return inst

    def discover_builtin(self) -> None:
        import ucip.engines as pkg

        for mod in pkgutil.iter_modules(pkg.__path__):
            if mod.name.startswith("_"):  # private helper modules (e.g. _shared), not engines
                continue
            name = f"{pkg.__name__}.{mod.name}"
            try:
                module = importlib.import_module(name)
            except Exception as exc:  # an engine with a broken import must not take down the platform
                self._load_errors[name] = f"{type(exc).__name__}: {exc}"
                log.warning("failed to load engine module %s: %s", name, exc)
                continue
            for obj in vars(module).values():
                if (isinstance(obj, type) and issubclass(obj, Engine) and obj is not Engine
                        and getattr(obj, "id", None) and obj.__module__ == module.__name__):
                    if obj.id not in self._engines:
                        self.register(obj)

    def discover_entry_points(self) -> None:
        try:
            eps = metadata.entry_points(group=ENTRY_POINT_GROUP)
        except Exception:  # pragma: no cover
            return
        for ep in eps:
            try:
                cls = ep.load()
                if isinstance(cls, type) and issubclass(cls, Engine) and cls.id not in self._engines:
                    self.register(cls)
            except Exception as exc:
                self._load_errors[ep.name] = f"{type(exc).__name__}: {exc}"

    # ----------------------------------------------------------------- queries
    def get(self, engine_id: str) -> Engine:
        try:
            return self._engines[engine_id]
        except KeyError:
            raise EngineNotFoundError(f"unknown engine '{engine_id}'") from None

    def ids(self) -> list[str]:
        return [e.id for e in sorted(self._engines.values(), key=lambda e: e.number)]

    def engines(self) -> list[Engine]:
        return sorted(self._engines.values(), key=lambda e: e.number)

    def describe_all(self) -> list[EngineMetadata]:
        return [e.describe() for e in self.engines()]

    def set_enabled(self, engine_id: str, enabled: bool) -> None:
        self.get(engine_id).enabled = enabled

    @property
    def load_errors(self) -> dict[str, str]:
        return dict(self._load_errors)

    def search(self, text: str | None = None, *, capability: str | None = None, domain: str | None = None,
               subsystem: str | None = None, modality: str | None = None, available_only: bool = False) -> list[dict[str, Any]]:
        """Search algorithms across engines. Returns flat (engine, algorithm) hits."""
        hits: list[dict[str, Any]] = []
        q = (text or "").lower()
        for e in self.engines():
            md = e.describe()
            if domain and domain not in md.domains:
                continue
            if subsystem and subsystem != md.subsystem:
                continue
            if modality and modality not in md.data_modalities:
                continue
            for a in md.algorithms:
                if capability and capability not in a.capabilities:
                    continue
                if available_only and not a.available:
                    continue
                hay = " ".join([md.name, md.description, a.id, a.name, a.description, *a.capabilities]).lower()
                if q and not all(tok in hay for tok in q.split()):
                    continue
                hits.append({"engine_id": e.id, "engine_name": md.name, "algorithm_id": a.id, "algorithm": a.name,
                             "capabilities": a.capabilities, "available": a.available, "status": a.status.value})
        return hits

    def summary(self) -> dict[str, Any]:
        mds = self.describe_all()
        n_alg = sum(len(m.algorithms) for m in mds)
        n_avail = sum(1 for m in mds for a in m.algorithms if a.available)
        return {"engines": len(mds), "enabled_engines": sum(1 for m in mds if m.enabled),
                "algorithms": n_alg, "available_algorithms": n_avail, "load_errors": self.load_errors}


_default: EngineRegistry | None = None
_default_lock = threading.Lock()


def get_registry() -> EngineRegistry:
    """Process-wide registry with built-in and entry-point engines loaded."""
    global _default
    with _default_lock:
        if _default is None:
            reg = EngineRegistry()
            reg.discover_builtin()
            reg.discover_entry_points()
            _default = reg
        return _default
