"""Lightweight resource monitoring (no psutil dependency): CPU load, memory, GPU, storage."""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
from typing import Any


def _meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                k, v = line.split(":", 1)
                out[k] = int(v.strip().split()[0]) * 1024
    except OSError:
        pass
    return out


def gpu_info() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in r.stdout.strip().splitlines():
        name, util, used, total = [x.strip() for x in line.split(",")]
        gpus.append({"name": name, "utilization_pct": float(util), "memory_used_mb": float(used), "memory_total_mb": float(total)})
    return gpus


def snapshot(store=None) -> dict[str, Any]:
    mem = _meminfo()
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    total, avail = mem.get("MemTotal", 0), mem.get("MemAvailable", 0)
    snap = {
        "cpu_count": os.cpu_count(),
        "load_avg": {"1m": load[0], "5m": load[1], "15m": load[2]},
        "cpu_utilization_est": min(1.0, load[0] / max(1, os.cpu_count() or 1)),
        "memory": {"total_bytes": total, "available_bytes": avail, "used_fraction": (1 - avail / total) if total else None},
        "process": {"max_rss_kb": ru.ru_maxrss, "user_cpu_s": ru.ru_utime, "system_cpu_s": ru.ru_stime},
        "gpus": gpu_info(),
    }
    if store is not None:
        du = shutil.disk_usage(store.home)
        snap["storage"] = {"ucip_home": str(store.home), "used_by_ucip_bytes": store.storage_bytes(),
                           "disk_free_bytes": du.free, "disk_total_bytes": du.total, "backends": store.describe()}
    return snap
