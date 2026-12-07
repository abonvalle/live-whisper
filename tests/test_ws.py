from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from server.main import app

    with TestClient(app) as test_client:
        yield test_client


def pcm(seconds: float, level: float = 0.05) -> bytes:
    samples = np.full(int(seconds * 16000), level, dtype=np.float32)
    return (samples * 32767).astype("<i2").tobytes()


def collect(socket, limit: int = 200) -> list[dict]:
    messages = []
    for _ in range(limit):
        message = json.loads(socket.receive_text())
        messages.append(message)
        if message["type"] in {"done", "error"}:
            break
    return messages


def test_start_stream_and_get_a_final(client):
    with client.websocket_connect("/ws/stream") as socket:
        socket.send_text(json.dumps({"type": "start", "language": "fr"}))
        ready = json.loads(socket.receive_text())
        assert ready["type"] == "ready"
        assert ready["engine"] == "mock"

        socket.send_bytes(pcm(1.0))
        socket.send_bytes(pcm(1.0))
        socket.send_bytes(pcm(1.0))
        socket.send_text(json.dumps({"type": "stop"}))
        messages = collect(socket)

    kinds = [message["type"] for message in messages]
    assert "done" in kinds
    finals = [message for message in messages if message["type"] == "final"]
    assert finals and finals[0]["text"]
    assert any(message["type"] == "partial" for message in messages)
    assert messages[-1]["type"] == "done"


def test_legacy_path_is_an_alias_for_the_stream(client):
    """Clients still pointing at /ws must not get an opaque 403."""
    with client.websocket_connect("/ws") as socket:
        socket.send_text(json.dumps({"type": "start", "language": "fr"}))
        ready = json.loads(socket.receive_text())
        assert ready["type"] == "ready"
        socket.send_text(json.dumps({"type": "stop"}))
        messages = collect(socket)
    assert messages[-1]["type"] == "done"


def test_legacy_path_also_explains_the_old_protocol(client):
    with client.websocket_connect("/ws") as socket:
        socket.send_text("audio/webm;codecs=opus")
        error = json.loads(socket.receive_text())
        assert error["type"] == "error"
        assert error["code"] == "legacy_protocol"


def test_legacy_protocol_gets_a_clear_error(client):
    with client.websocket_connect("/ws/stream") as socket:
        socket.send_text("audio/webm;codecs=opus")
        error = json.loads(socket.receive_text())
        assert error["type"] == "error"
        assert error["code"] == "legacy_protocol"


def test_bad_start_message_is_rejected(client):
    with client.websocket_connect("/ws/stream") as socket:
        socket.send_text('{"type":"nope"}')
        error = json.loads(socket.receive_text())
        assert error["code"] == "bad_request"


def test_config_updates_keyterms(client):
    with client.websocket_connect("/ws/stream") as socket:
        socket.send_text(json.dumps({"type": "start", "language": "fr"}))
        json.loads(socket.receive_text())  # ready
        socket.send_text(json.dumps({"type": "config", "keyterms": ["Gemma"]}))
        socket.send_text(json.dumps({"type": "stop"}))
        messages = collect(socket)
    assert messages[-1]["type"] == "done"


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["engine"] == "mock"
