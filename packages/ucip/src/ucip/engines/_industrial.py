"""Read-only industrial connectors (OPC UA, MQTT) used by the digital twin engine.

Safety contract (see docs/SECURITY_MODEL.md):

* Off by default. An endpoint is reachable only if an administrator lists it in the ``UCIP_INDUSTRIAL_ENDPOINTS``
  environment variable (comma-separated URLs such as ``opc.tcp://plc-gw.example:4840`` or
  ``mqtts://broker.example:8883``). Scheme, host and port must match exactly.
* Every run needs the ``external_connection`` approval on its request. ``Engine.execute`` and ``JobManager.submit``
  enforce it; nothing in the platform grants it automatically (research agents, workflows and the MCP server never do).
* Read paths only. OPC UA: one session and the Read service for the Value attribute. MQTT: CONNECT and SUBSCRIBE at
  QoS 0, with no will message. This module contains no write, method-call, node-management or publish code, and a
  test scans its source to keep it that way.
* Anonymous sessions only. Credentials are never accepted as inputs or in URLs, because requests are stored in job
  records.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from ucip.core.errors import InputValidationError

ENDPOINT_ENV = "UCIP_INDUSTRIAL_ENDPOINTS"
DEFAULT_PORTS = {"opc.tcp": 4840, "mqtt": 1883, "mqtts": 8883}
MAX_PAYLOAD_BYTES = 65_536


def _parse(url: str) -> tuple[str, str, int]:
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError as exc:
        raise InputValidationError(f"invalid endpoint URL: {exc}") from None
    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        raise InputValidationError(f"unsupported endpoint scheme '{scheme}' (use one of {sorted(DEFAULT_PORTS)})")
    if parts.username or parts.password:
        raise InputValidationError("credentials are not accepted in endpoint URLs")
    if not parts.hostname:
        raise InputValidationError("endpoint URL has no host")
    return scheme, parts.hostname.lower(), port or DEFAULT_PORTS[scheme]


def allowed_endpoints() -> set[tuple[str, str, int]]:
    """Endpoints the deployment allows, from ``UCIP_INDUSTRIAL_ENDPOINTS`` (read at call time)."""
    raw = os.environ.get(ENDPOINT_ENV, "")
    return {_parse(u) for u in raw.split(",") if u.strip()}


def check_endpoint(url: str, schemes: tuple[str, ...]) -> tuple[str, str, int]:
    """Parse ``url`` and require it to be on the administrator's allow-list."""
    scheme, host, port = _parse(url)
    if scheme not in schemes:
        raise InputValidationError(f"this connector takes {' or '.join(schemes)} endpoints, not '{scheme}'")
    if (scheme, host, port) not in allowed_endpoints():
        raise InputValidationError(
            f"endpoint {scheme}://{host}:{port} is not on the allow-list ({ENDPOINT_ENV}); an administrator must add it "
            "before any connection is made")
    return scheme, host, port


def _run_async(coro_factory: Callable[[], Any]) -> Any:
    """Run a coroutine whether or not this thread already has an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, int | float) and math.isfinite(float(v)):
        return float(v)
    return None


# --------------------------------------------------------------------------- OPC UA
def opcua_read(url: str, node_ids: dict[str, str], samples: int, interval_s: float, timeout_s: float,
               check_cancelled: Callable[[], None], progress: Callable[[float, str], None]) -> dict[str, Any]:
    """Poll the Value attribute of ``node_ids`` ``samples`` times over one anonymous session (Read service only)."""
    from asyncua import Client, ua

    ids: dict[str, Any] = {}
    for name, nid in node_ids.items():
        try:
            ids[name] = ua.NodeId.from_string(nid)
        except Exception as exc:  # asyncua raises several types for malformed ids
            raise InputValidationError(f"node '{name}': invalid OPC UA NodeId '{nid}' ({exc})") from None

    async def poll() -> dict[str, Any]:
        client = Client(url, timeout=timeout_s)
        names = list(ids)
        t: list[float] = []
        values: dict[str, list[float | None]] = {n: [] for n in names}
        status: dict[str, list[str]] = {n: [] for n in names}
        source_ts: dict[str, list[str | None]] = {n: [] for n in names}
        non_numeric: dict[str, int] = dict.fromkeys(names, 0)
        async with client:
            nodes = [client.get_node(ids[n]) for n in names]
            t0 = time.monotonic()
            for k in range(samples):
                check_cancelled()
                dvs = await client.read_attributes(nodes, ua.AttributeIds.Value)
                t.append(time.monotonic() - t0)
                for n, dv in zip(names, dvs, strict=True):
                    good = dv.StatusCode is None or dv.StatusCode.is_good()
                    val = _number(dv.Value.Value) if (good and dv.Value is not None) else None
                    if good and val is None:
                        non_numeric[n] += 1
                    values[n].append(val)
                    status[n].append("Good" if good else dv.StatusCode.name)
                    source_ts[n].append(dv.SourceTimestamp.isoformat() if dv.SourceTimestamp else None)
                progress((k + 1) / samples, f"read {k + 1}/{samples}")
                if k < samples - 1 and interval_s > 0:
                    await asyncio.sleep(interval_s)
        return {"t": t, "measurements": values, "status": status, "source_timestamps": source_ts,
                "non_numeric": non_numeric}

    try:
        return _run_async(poll)
    except InputValidationError:
        raise
    except (TimeoutError, OSError, ConnectionError) as exc:
        raise InputValidationError(f"could not read from {url}: {type(exc).__name__}: {exc}") from None


# --------------------------------------------------------------------------- MQTT
def _payload_value(payload: bytes, field: str | None) -> float | None:
    if len(payload) > MAX_PAYLOAD_BYTES:
        return None
    try:
        text = payload.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if field is not None:
        obj = obj.get(field) if isinstance(obj, dict) else None
    return _number(obj)


def mqtt_subscribe(host: str, port: int, tls: bool, topics: dict[str, str], duration_s: float, max_messages: int,
                   json_field: str | None, timeout_s: float, check_cancelled: Callable[[], None],
                   progress: Callable[[float, str], None]) -> dict[str, Any]:
    """Subscribe (QoS 0) to ``topics`` for ``duration_s`` or until ``max_messages`` arrive. Never publishes."""
    import paho.mqtt.client as mqtt

    filters = list(dict.fromkeys(topics.values()))
    received: list[tuple[float, str, bytes]] = []
    lock = threading.Lock()
    connected, subscribed, done = threading.Event(), threading.Event(), threading.Event()
    failure: list[str] = []

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            failure.append(f"broker refused the connection: {reason_code}")
        connected.set()

    def on_subscribe(client, userdata, mid, reason_codes, properties):
        bad = [str(rc) for rc in reason_codes if rc.is_failure]
        if bad:
            failure.append(f"broker refused the subscription: {bad}")
        subscribed.set()

    def on_message(client, userdata, msg):
        with lock:
            if len(received) < max_messages:
                received.append((time.monotonic(), msg.topic, bytes(msg.payload)))
            if len(received) >= max_messages:
                done.set()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"ucip-ro-{uuid.uuid4().hex[:12]}",
                         clean_session=True, protocol=mqtt.MQTTv311, reconnect_on_failure=False)
    client.connect_timeout = timeout_s
    client.on_connect, client.on_subscribe, client.on_message = on_connect, on_subscribe, on_message
    if tls:
        client.tls_set()  # system CA bundle, certificate and hostname verification on
    try:
        client.connect(host, port, keepalive=max(10, int(timeout_s) * 2))
    except (OSError, ConnectionError) as exc:
        raise InputValidationError(f"could not connect to {host}:{port}: {type(exc).__name__}: {exc}") from None
    client.loop_start()
    try:
        if not connected.wait(timeout_s) or failure:
            raise InputValidationError(failure[0] if failure else f"no CONNACK from {host}:{port} within {timeout_s} s")
        client.subscribe([(f, 0) for f in filters])
        if not subscribed.wait(timeout_s) or failure:
            raise InputValidationError(failure[0] if failure else f"no SUBACK from {host}:{port} within {timeout_s} s")
        t0 = time.monotonic()
        while (elapsed := time.monotonic() - t0) < duration_s and not done.is_set():
            check_cancelled()
            progress(min(1.0, elapsed / duration_s), f"{len(received)} messages")
            done.wait(min(0.2, duration_s - elapsed))
    finally:
        client.disconnect()
        client.loop_stop()

    names_for = {f: [n for n, tf in topics.items() if tf == f] for f in filters}
    times: list[float] = []
    values: dict[str, list[float | None]] = {n: [] for n in topics}
    rejected = 0
    with lock:
        msgs = list(received)
    t_first = msgs[0][0] if msgs else 0.0
    for ts, topic, payload in msgs:
        names = [n for f in filters if mqtt.topic_matches_sub(f, topic) for n in names_for[f]]
        val = _payload_value(payload, json_field)
        if val is None or not names:
            rejected += 1
            continue
        times.append(ts - t_first)
        for n in topics:
            values[n].append(val if n in names else None)
    return {"t": times, "measurements": values, "messages": len(msgs), "rejected_payloads": rejected}
