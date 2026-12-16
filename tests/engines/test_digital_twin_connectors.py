"""Read-only industrial connectors: allow-list, approval gate, and reads against local test servers.

The OPC UA server is asyncua's own, in-process on 127.0.0.1. The MQTT broker is a minimal MQTT 3.1.1 implementation
written here: it records every packet type the client sends, so the test can show the client never publishes.
"""

import asyncio
import inspect
import re
import socket
import struct
import threading
import time

import pytest
from ucip.core.schemas import EngineRequest, ExecutionStatus

ENV = "UCIP_INDUSTRIAL_ENDPOINTS"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _execute(registry, algorithm_id, approvals=("external_connection",), **inputs):
    req = EngineRequest(engine_id="digital_twin", algorithm_id=algorithm_id, inputs=inputs, approvals=list(approvals))
    return registry.get("digital_twin").execute(req)


# --------------------------------------------------------------------------- source scan
def test_connector_module_has_no_write_paths():
    from ucip.engines import _industrial

    src = inspect.getsource(_industrial)
    code = re.sub(r'""".*?"""', "", src, flags=re.S)  # docstrings describe what is absent
    forbidden = re.findall(r"\.(publish|will_set|write_\w+|set_value\w*|set_attribute\w*|call_method|call|add_\w+|"
                           r"delete_\w+|register_\w+|import_xml|create_subscription)\(", code)
    assert forbidden == []


# --------------------------------------------------------------------------- gate
def test_approval_and_allow_list_are_required(registry, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    inputs = {"endpoint": "opc.tcp://127.0.0.1:4840", "nodes": {"temp": "ns=2;i=2"}}
    res = _execute(registry, "opcua_read", approvals=(), **inputs)
    assert res.status == ExecutionStatus.FAILED and "ApprovalRequiredError" in res.errors[0]
    res = _execute(registry, "opcua_read", **inputs)
    assert res.status == ExecutionStatus.FAILED and "allow-list" in res.errors[0]
    monkeypatch.setenv(ENV, "opc.tcp://127.0.0.1:4841")  # a different port is not a match
    assert "allow-list" in _execute(registry, "opcua_read", **inputs).errors[0]
    monkeypatch.setenv(ENV, "opc.tcp://127.0.0.1:4840")
    res = _execute(registry, "opcua_read", **{**inputs, "endpoint": "opc.tcp://user:pw@127.0.0.1:4840"})
    assert "credentials" in res.errors[0]
    res = _execute(registry, "mqtt_subscribe", endpoint="opc.tcp://127.0.0.1:4840", topics={"a": "x"})
    assert "takes mqtt" in res.errors[0]
    md = registry.get("digital_twin").algorithm_metadata(registry.get("digital_twin")._algo("opcua_read"))
    assert md.approval_required == "external_connection" and not md.deterministic


def test_job_manager_refuses_without_approval(registry, tmp_path):
    from ucip.runtime.jobs import JobManager
    from ucip.runtime.store import Store

    jm = JobManager(Store(tmp_path), registry, isolation="thread", max_workers=1)
    req = EngineRequest(engine_id="digital_twin", algorithm_id="opcua_read", seed=1,
                        inputs={"endpoint": "opc.tcp://127.0.0.1:4840", "nodes": {"temp": "ns=2;i=2"}})
    with pytest.raises(PermissionError, match="external_connection"):
        jm.submit(req)


# --------------------------------------------------------------------------- OPC UA
@pytest.fixture
def opcua_server():
    asyncua = pytest.importorskip("asyncua")
    port = _free_port()
    url = f"opc.tcp://127.0.0.1:{port}/ucip/test"
    state: dict = {}
    ready, stop = threading.Event(), threading.Event()

    async def serve():
        server = asyncua.Server()
        await server.init()
        server.set_endpoint(url)
        idx = await server.register_namespace("urn:ucip:test")
        obj = await server.nodes.objects.add_object(idx, "Line1")
        temp = await obj.add_variable(idx, "Temp", 21.5)
        count = await obj.add_variable(idx, "Count", 0)
        label = await obj.add_variable(idx, "Label", "ok")
        await temp.set_writable()  # writable on the server, so a client write would succeed if one were attempted
        state.update(temp=temp.nodeid.to_string(), count=count.nodeid.to_string(), label=label.nodeid.to_string())
        async with server:
            state["temp_node"] = temp
            ready.set()
            k = 0
            while not stop.is_set():
                k += 1
                await count.write_value(k)
                await asyncio.sleep(0.02)
            state["final_temp"] = await temp.read_value()

    th = threading.Thread(target=lambda: asyncio.run(serve()), daemon=True)
    th.start()
    assert ready.wait(20), "OPC UA test server did not start"
    yield url, state
    stop.set()
    th.join(20)


def test_opcua_read_against_local_server(registry, monkeypatch, opcua_server):
    url, nodes = opcua_server
    monkeypatch.setenv(ENV, f"opc.tcp://127.0.0.1:{url.split(':')[2].split('/')[0]}")
    res = _execute(registry, "opcua_read", endpoint=url, samples=5, interval_s=0.05,
                   nodes={"temp": nodes["temp"], "count": nodes["count"], "label": nodes["label"],
                          "missing": "ns=2;s=DoesNotExist"})
    assert res.status == ExecutionStatus.SUCCEEDED, res.errors
    o = res.outputs
    assert o["samples"] == 5 and o["measurements"]["temp"] == [21.5] * 5
    counts = o["measurements"]["count"]
    assert all(isinstance(c, float) for c in counts) and counts == sorted(counts) and counts[-1] > counts[0]
    assert o["measurements"]["label"] == [None] * 5 and o["non_numeric"]["label"] == 5  # strings are not coerced
    assert o["measurements"]["missing"] == [None] * 5 and o["status"]["missing"][0] == "BadNodeIdUnknown"
    assert all(b > a for a, b in zip(o["t"], o["t"][1:], strict=False))
    assert any("not reproducible" in w for w in res.warnings)
    assert {c["name"]: c["passed"] for c in res.validation.checks}["all_reads_good"] is False


def test_opcua_bad_node_id_rejected(registry, monkeypatch):
    pytest.importorskip("asyncua")
    monkeypatch.setenv(ENV, "opc.tcp://127.0.0.1:4840")
    res = _execute(registry, "opcua_read", endpoint="opc.tcp://127.0.0.1:4840", nodes={"a": "not a node id"})
    assert res.status == ExecutionStatus.FAILED and "NodeId" in res.errors[0]


# --------------------------------------------------------------------------- MQTT
class MiniBroker:
    """Just enough MQTT 3.1.1 for one subscriber: CONNACK, SUBACK, PINGRESP, and PUBLISH (QoS 0) of queued messages."""

    def __init__(self, messages):
        self.port = _free_port()
        self.messages = messages  # (topic, payload bytes)
        self.client_packets: list[int] = []
        self.subscriptions: list[tuple[str, int]] = []
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", self.port))
        self.sock.listen(1)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    @staticmethod
    def _read_packet(conn):
        head = conn.recv(1)
        if not head:
            return None, b""
        mult, length = 1, 0
        while True:
            b = conn.recv(1)[0]
            length += (b & 0x7F) * mult
            mult *= 128
            if not b & 0x80:
                break
        body = b""
        while len(body) < length:
            body += conn.recv(length - len(body))
        return head[0], body

    @staticmethod
    def _publish(topic: str, payload: bytes) -> bytes:
        t = topic.encode()
        body = struct.pack("!H", len(t)) + t + payload
        n, rem = len(body), b""
        while True:
            b, n = n % 128, n // 128
            rem += bytes([b | (0x80 if n else 0)])
            if not n:
                break
        return bytes([0x30]) + rem + body

    def _serve(self):
        conn, _ = self.sock.accept()
        conn.settimeout(30)
        with conn:
            while True:
                kind, body = self._read_packet(conn)
                if kind is None:
                    return
                self.client_packets.append(kind >> 4)
                if kind >> 4 == 1:  # CONNECT
                    conn.sendall(b"\x20\x02\x00\x00")
                elif kind >> 4 == 8:  # SUBSCRIBE
                    mid, i, granted = body[:2], 2, []
                    while i < len(body):
                        ln = struct.unpack("!H", body[i:i + 2])[0]
                        self.subscriptions.append((body[i + 2:i + 2 + ln].decode(), body[i + 2 + ln]))
                        granted.append(0)
                        i += 3 + ln
                    conn.sendall(bytes([0x90, 2 + len(granted)]) + mid + bytes(granted))
                    time.sleep(0.05)
                    for topic, payload in self.messages:
                        conn.sendall(self._publish(topic, payload))
                elif kind >> 4 == 12:  # PINGREQ
                    conn.sendall(b"\xd0\x00")
                elif kind >> 4 == 14:  # DISCONNECT
                    return


def test_mqtt_subscribe_is_read_only(registry, monkeypatch):
    pytest.importorskip("paho.mqtt")
    msgs = [("plant/line1/temp", b"20.5"), ("plant/line1/pressure", b'{"value": 1.25, "unit": "bar"}'),
            ("plant/line1/temp", b"not a number"), ("plant/line1/temp", b'{"value": 21.0}'),
            ("plant/line2/temp", b"99")]
    broker = MiniBroker(msgs)
    monkeypatch.setenv(ENV, f"mqtt://127.0.0.1:{broker.port}")
    res = _execute(registry, "mqtt_subscribe", endpoint=f"mqtt://127.0.0.1:{broker.port}", duration_s=5,
                   max_messages=len(msgs), json_field="value",
                   topics={"temp": "plant/line1/temp", "pressure": "plant/+/pressure", "other": "plant/line2/#"})
    assert res.status == ExecutionStatus.SUCCEEDED, res.errors
    o = res.outputs
    assert o["messages"] == 5
    # the bare "20.5" and "99" are JSON numbers, but json_field asks for an object field, so they are rejected too
    assert o["rejected_payloads"] == 3
    assert o["measurements"] == {"temp": [None, 21.0], "pressure": [1.25, None], "other": [None, None]}
    broker.thread.join(10)
    assert 3 not in broker.client_packets, "the client sent a PUBLISH"
    assert broker.client_packets[0] == 1 and 8 in broker.client_packets  # CONNECT, SUBSCRIBE
    assert sorted(broker.subscriptions) == [("plant/+/pressure", 0), ("plant/line1/temp", 0), ("plant/line2/#", 0)]


def test_mqtt_plain_numbers_and_bad_filters(registry, monkeypatch):
    pytest.importorskip("paho.mqtt")
    broker = MiniBroker([("s/a", b"1"), ("s/a", b"2.5"), ("s/a", b"true")])
    monkeypatch.setenv(ENV, f"mqtt://127.0.0.1:{broker.port}")
    res = _execute(registry, "mqtt_subscribe", endpoint=f"mqtt://127.0.0.1:{broker.port}", topics={"a": "s/a"},
                   duration_s=5, max_messages=3)
    assert res.status == ExecutionStatus.SUCCEEDED, res.errors
    assert res.outputs["measurements"]["a"] == [1.0, 2.5, 1.0]
    broker.thread.join(10)
    bad = _execute(registry, "mqtt_subscribe", endpoint=f"mqtt://127.0.0.1:{broker.port}", topics={"a": "s/#/x"})
    assert bad.status == ExecutionStatus.FAILED and "topic filter" in bad.errors[0]
