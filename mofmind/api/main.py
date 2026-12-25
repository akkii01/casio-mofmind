"""FastAPI MofLife Cloud Service: /v1/sync, SSE diary stream, trajectory & UI (PRD Sec 3.4)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette.sse import EventSourceResponse

from mofmind.agents.graph import run_moflife_agent
from mofmind.agents.tools import inspect_mofbrain_latent_trajectory
from mofmind.core.decorators import PrivacyViolationError, inspect_payload_privacy
from mofmind.domain.events import SnapshotModel

SYNC_STORE: dict[str, dict[str, Any]] = {}


class HealthPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    battery_pct: int = Field(ge=0, le=100)
    shell_temp_c: float


class SyncRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    moflin_id: str
    device_day: int = Field(ge=1)
    fw: str = "mofbrain-onnx-v1"
    snapshots: list[SnapshotModel] = Field(min_length=1)
    health: HealthPayload


app = FastAPI(title="Casio MofMind — MofLife Companion API", version="1.0.0")


@app.get("/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "casio-mofmind",
        "privacy_guard": "enabled",
        "synced_moflins": len(SYNC_STORE),
    }


@app.post("/v1/sync")
def sync_snapshots(req: SyncRequest) -> dict[str, Any]:
    try:
        inspect_payload_privacy(req)
    except PrivacyViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    SYNC_STORE[req.moflin_id] = req.model_dump()
    return {
        "status": "accepted",
        "moflin_id": req.moflin_id,
        "device_day": req.device_day,
        "snapshots_received": len(req.snapshots),
    }


@app.get("/v1/moflins/{moflin_id}/trajectory")
def get_trajectory(moflin_id: str, days: int = 7, end_day: int = 23) -> dict[str, Any]:
    return inspect_mofbrain_latent_trajectory(moflin_id=moflin_id, days=days, end_day=end_day)


@app.get("/v1/moflins/{moflin_id}/diary/stream")
async def stream_diary(moflin_id: str, end_day: int = 23) -> EventSourceResponse:
    synced = SYNC_STORE.get(moflin_id, {})
    health_d = synced.get("health", {"battery_pct": 41, "shell_temp_c": 33.8})
    res = run_moflife_agent(
        moflin_id=moflin_id,
        end_day=end_day,
        battery_pct=int(health_d["battery_pct"]),
        shell_temp_c=float(health_d["shell_temp_c"]),
    )
    diary = res["approved_diary"]
    critic = res["critic"]

    async def event_gen() -> AsyncIterator[dict[str, str]]:
        words = diary["diary_text"].split()
        for i in range(0, len(words), 6):
            chunk = " ".join(words[i : i + 6]) + " "
            yield {"event": "token", "data": json.dumps({"text": chunk})}
            await asyncio.sleep(0.01)
        yield {
            "event": "done",
            "data": json.dumps(
                {
                    "critic": {
                        "privacy": critic["privacy"],
                        "clinical": critic["clinical"],
                        "rewrites": res.get("rewrites", 0),
                    },
                    "care_tip_ids": diary["care_tip_ids"],
                    "bonding_tip": diary["bonding_tip"],
                    "care_note": diary.get("care_note"),
                    "faithfulness": critic["faithfulness"],
                }
            ),
        }

    return EventSourceResponse(event_gen())


@app.get("/", response_class=HTMLResponse)
def moflife_ui() -> str:
    """Simple dark HTML MofLife diary & latent trajectory viewer (PRD Sec 1.7)."""
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Casio MofMind — MofLife Console</title>
<style>
body{font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:28px;}
.card{background:#111827;border:1px solid #1e293b;border-radius:14px;padding:22px;max-width:860px;margin:auto;}
h1{color:#38bdf8;margin-top:0;} button{background:#0284c7;color:#fff;border:none;padding:10px 16px;border-radius:8px;cursor:pointer;margin-right:8px;}
pre{background:#020617;padding:14px;border-radius:8px;overflow:auto;color:#34d399;white-space:pre-wrap;}
</style></head><body><div class="card">
<h1>Casio MofMind — MofLife Companion Console</h1>
<p>Multimodal Affective Neural Engine (PyTorch &rarr; ONNX &lt;15 ms) &amp; Privacy-Bounded Multi-Agent Diary</p>
<p>OpenAPI Docs: <a href="/docs" style="color:#38bdf8">/docs</a> | Health: <a href="/v1/health" style="color:#38bdf8">/v1/health</a></p>
<button onclick="loadTraj()">Load 7-Day Latent Trajectory (MF-7Q2K9)</button>
<button onclick="streamDiary()">Stream Privacy-Checked Diary</button>
<pre id="out">Click a button above to inspect live MofMind outputs...</pre>
<script>
async function loadTraj(){
  const r = await fetch('/v1/moflins/MF-7Q2K9/trajectory?days=7&end_day=23');
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
}
function streamDiary(){
  const out = document.getElementById('out');
  out.textContent = '';
  const es = new EventSource('/v1/moflins/MF-7Q2K9/diary/stream?end_day=23');
  es.addEventListener('token', e => { out.textContent += JSON.parse(e.data).text; });
  es.addEventListener('done', e => {
    out.textContent += '\\n\\n--- Critic & Care Plan ---\\n' + JSON.stringify(JSON.parse(e.data), null, 2);
    es.close();
  });
}
</script></div></body></html>"""