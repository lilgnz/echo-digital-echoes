"""
Echo — Backend Orchestrator (FastAPI)
Frontend <-> Backend Orchestrator <-> LLM Inference Engine <-> Vector Steering Layer

Endpoints:
  GET  /health
  GET  /vectors                 — list steering vectors + layers
  POST /vectors/build           — build a vector from labelled pairs (200 pairs)
  WS   /ws/generate             — stream tokens live; steering applied per-token
  POST /scrub                   — {token_index} -> truncate KV-cache, reseed
  POST /attention-box           — {token_positions, strength 2.0-5.0}
  POST /steer                   — {tension, tone, focus, strength}

Run:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
Test: curl http://localhost:8000/health
"""
from __future__ import annotations
import json, time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from steering import SteeringState, AttentionBox, STEERING_LAYER
from model import EchoModel, MODEL_ID

app = FastAPI(title="Echo — Real-time LLM Narrative Steering", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Prototype=True on this dev machine (no 24GB GPU here).
# Set prototype=False + load weights on the GPU host.
model = EchoModel(prototype=True)
steering = SteeringState()
attention_boxes: list[AttentionBox] = []


class SteerRequest(BaseModel):
    tension: float = Field(0.0, ge=-1.0, le=1.0)   # -1 Resolution .. +1 Tension
    tone: float = Field(0.0, ge=-1.0, le=1.0)      # -1 Tender .. +1 Wondrous
    focus: float = Field(-1.0, ge=-1.0, le=1.0)    # -1 Elara .. +1 Narrator
    strength: float = Field(1.0, ge=0.0, le=2.0)


class ScrubRequest(BaseModel):
    token_index: int = Field(..., ge=0)


class AttentionBoxRequest(BaseModel):
    token_positions: list[int]
    strength: float = Field(3.0, ge=2.0, le=5.0)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "steering_layer": STEERING_LAYER,
            "prototype": model.prototype, "kv_tokens": len(model.state.tokens)}


@app.get("/vectors")
def list_vectors():
    return {"layer": STEERING_LAYER, "layers": [16, 17, 18, 19, 20],
            "vectors": list(steering.vectors.keys()),
            "state": steering.describe()}


@app.post("/steer")
def set_steer(req: SteerRequest):
    steering.tension, steering.tone, steering.focus, steering.strength = (
        req.tension, req.tone, req.focus, req.strength)
    return steering.describe()


@app.post("/scrub")
def scrub(req: ScrubRequest):
    seed = model.scrub_to(req.token_index)
    return {"token_index": req.token_index, "new_seed": seed,
            "kv_tokens": len(model.state.tokens),
            "note": "KV-cache truncated to token N; generation continues with new seed."}


@app.post("/attention-box")
def add_attention_box(req: AttentionBoxRequest):
    box = AttentionBox(req.token_positions, req.strength)
    attention_boxes.append(box)
    return {"boxes": len(attention_boxes), "positions": req.token_positions,
            "strength": box.strength,
            "note": "Bias added BEFORE attention softmax at layer 15."}


@app.websocket("/ws/generate")
async def ws_generate(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            prompt = msg.get("prompt", "")
            t0 = time.time()
            n = 0
            async for token in model.stream(prompt, steering=steering,
                                            attention_boxes=attention_boxes):
                n += 1
                await ws.send_json({"type": "token", "text": token,
                                    "index": len(model.state.tokens)})
            dt = time.time() - t0
            await ws.send_json({"type": "done", "tokens": n,
                                "ms_per_token": round(1000 * dt / max(n, 1), 1),
                                "kv_tokens": len(model.state.tokens)})
    except WebSocketDisconnect:
        pass
