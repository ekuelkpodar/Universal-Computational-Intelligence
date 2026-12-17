"""The process-wide multiprocessing context for UCIP worker processes.

Python has one forkserver per process, and whichever code starts it first decides what it preloads.
Every part of UCIP that starts worker processes (isolated jobs, budgeted SymPy calls) therefore uses
this single context, which preloads the whole engine registry so workers start warm.
Correctness never depends on the preload: workers load what they need themselves when it is missing.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading

_ctx = None
_lock = threading.Lock()


def worker_context():
    """Forkserver context with the engine registry preloaded (``spawn`` where forkserver is unavailable).

    ``UCIP_MP_START`` overrides the start method.
    """
    global _ctx
    with _lock:
        if _ctx is None:
            method = os.environ.get("UCIP_MP_START", "forkserver")
            if method not in mp.get_all_start_methods():
                method = "spawn"
            ctx = mp.get_context(method)
            if method == "forkserver":
                ctx.set_forkserver_preload(["ucip.runtime._preload"])
            _ctx = ctx
        return _ctx
