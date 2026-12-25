"""Integration tests for AES-GCM BleLink, EventBus backpressure & FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from mofmind.api.main import app
from mofmind.bus.ble_link import BleLink
from mofmind.bus.event_bus import EventBus
from mofmind.domain.events import HealthEvent


@pytest.mark.asyncio
async def test_ble_link_encryption_and_bus_backpressure() -> None:
    bus = EventBus(maxsize=1)
    q = bus.subscribe("device.health")
    link = BleLink(bus, mtu=20)

    ev = HealthEvent(battery_pct=41, shell_temp_c=33.8)
    n_chunks = await link.publish_event("device.health", ev)
    assert n_chunks >= 2

    # Second publish while queue is full must drop without blocking (backpressure)
    await bus.publish("device.health", b"overflow", timeout=0.02)
    assert bus.dropped["device.health"] == 1

    wire = await q.get()
    decoded = link.decrypt_event(wire)
    assert decoded.battery_pct == 41


def test_fastapi_sync_trajectory_and_sse_diary() -> None:
    client = TestClient(app)

    r_h = client.get("/v1/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Casio MofMind" in r_ui.text

    payload = {
        "moflin_id": "MF-7Q2K9",
        "device_day": 23,
        "fw": "mofbrain-onnx-v1",
        "snapshots": [
            {
                "ts": "2026-12-07T08:10:12+09:00",
                "va": [0.62, 0.35],
                "personality": [0.31, 0.18, 0.22, 0.29],
                "familiarity": 0.91,
                "gesture": "nuzzle_left",
                "event": "stroke_head",
            }
        ],
        "health": {"battery_pct": 41, "shell_temp_c": 33.8},
    }
    r_sync = client.post("/v1/sync", json=payload)
    assert r_sync.status_code == 200
    assert r_sync.json()["status"] == "accepted"

    r_traj = client.get("/v1/moflins/MF-7Q2K9/trajectory?days=7&end_day=23")
    assert r_traj.status_code == 200
    assert "personality_now" in r_traj.json()

    r_sse = client.get("/v1/moflins/MF-7Q2K9/diary/stream?end_day=23")
    assert r_sse.status_code == 200
    assert "event: done" in r_sse.text