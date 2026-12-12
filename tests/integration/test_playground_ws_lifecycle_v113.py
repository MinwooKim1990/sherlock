"""Playground WebSocket lifecycle regressions."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import playground.server as server


@pytest.fixture(autouse=True)
def _clear_sessions():
    server.SESSIONS.clear()
    yield
    server.SESSIONS.clear()


def test_unknown_session_closes_with_terminal_code() -> None:
    client = TestClient(server.app)

    with client.websocket_connect("/ws/missing") as websocket:
        assert websocket.receive_json() == {
            "type": "error",
            "data": {"message": "no such session"},
        }
        with pytest.raises(WebSocketDisconnect) as exc_info:
            websocket.receive_json()

    assert exc_info.value.code == 4404


def test_client_disconnect_does_not_wait_for_an_event() -> None:
    server.SESSIONS["live"] = SimpleNamespace(queue=asyncio.Queue())
    client = TestClient(server.app)

    with client.websocket_connect("/ws/live") as websocket:
        websocket.close()


def test_browser_stops_reconnecting_an_expired_session() -> None:
    app_js = (server.STATIC / "app.js").read_text(encoding="utf-8")

    assert "event.code === 4404" in app_js
    assert "ws: session expired" in app_js
    assert "never reconnect forever" in app_js
