import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.inference.service import LearnerStateService

CKPT = os.environ.get("MACA_CHECKPOINT", "checkpoints/maca_m4.pt")
service: Optional[LearnerStateService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = LearnerStateService(CKPT)
    yield


app = FastAPI(title="MACA-PHF Learner State API", version="0.1", lifespan=lifespan)


class Behavior(BaseModel):
    hints: int = Field(0, ge=0)
    revisions: int = Field(0, ge=0)
    time_on_task: float = Field(0.0, ge=0)
    clicks: int = Field(0, ge=0)
    chart_type_changes: int = Field(0, ge=0)
    idle_ratio: float = Field(0.0, ge=0, le=1)
    seconds_since_previous: Optional[float] = Field(None, ge=0)


class Context(BaseModel):
    topic: int = Field(0, ge=0, le=5)        # ID sintetis; format asli perlu disepakati
    difficulty: int = Field(0, ge=0, le=2)
    task: int = Field(0, ge=0, le=2)


class InteractionRequest(BaseModel):
    session_id: str
    interaction_id: str
    text: str
    visualization: dict                      # Vega-Lite spec
    behavior: Behavior = Field(default_factory=Behavior)
    context: Context = Field(default_factory=Context)


@app.get("/health")
def health():
    return {"status": "ok", "checkpoint": CKPT, "config": service.cfg, "sessions": len(service.sessions)}


@app.post("/learner-state")
def learner_state(req: InteractionRequest):
    behavior = req.behavior.model_dump()
    since_prev = behavior.pop("seconds_since_previous")
    try:
        return service.update(req.session_id, req.interaction_id, req.text, req.visualization,
                              behavior, req.context.model_dump(), since_prev)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.delete("/sessions/{session_id}")
def reset_session(session_id: str):
    return {"session_id": session_id, "removed": service.reset(session_id)}