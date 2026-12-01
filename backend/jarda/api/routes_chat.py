"""Rotas de Chat Interativo, WebSocket Pré-Requisição (t < t_req) e Feedback Hebbiano u_t."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from jarda.cognitive.models import AgentRole

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str
    role_mode: AgentRole = AgentRole.ASSISTANT
    pre_call_resolution: Optional[str] = None
    bypass_pre_call: bool = False


class FeedbackRequest(BaseModel):
    turn_id: Optional[str] = None
    neuron_ids: Optional[List[str]] = None
    utility_u: float = Field(ge=-1.0, le=1.0)
    note: str = ""


@router.post("/api/chat")
async def post_chat(req: ChatRequest, request: Request):
    orch = request.app.state.orchestrator
    res = await orch.handle_turn(
        session_id=req.session_id,
        user_text=req.message,
        role_mode=req.role_mode,
        pre_call_resolution=req.pre_call_resolution,
        bypass_pre_call=req.bypass_pre_call,
    )
    return res.model_dump()


@router.post("/api/feedback")
async def post_feedback(req: FeedbackRequest, request: Request):
    orch = request.app.state.orchestrator
    return await orch.apply_feedback(
        turn_id=req.turn_id,
        neuron_ids=req.neuron_ids,
        utility_u=req.utility_u,
        note=req.note,
    )


@router.post("/api/chat/reset-fatigue")
async def reset_fatigue(request: Request):
    orch = request.app.state.orchestrator
    orch.pre_request.reset_fatigue()
    return {"fatigue": 0.0}


@router.websocket("/ws/pre-request")
async def ws_pre_request(websocket: WebSocket):
    await websocket.accept()
    orch = websocket.app.state.orchestrator
    try:
        while True:
            payload = await websocket.receive_json()
            draft = str(payload.get("draft", ""))
            raw_role = str(payload.get("role_mode", "assistant"))
            try:
                role_mode = AgentRole(raw_role)
            except ValueError:
                role_mode = AgentRole.ASSISTANT
            evaluation = await orch.evaluate_draft(draft, role_mode)
            await websocket.send_json(evaluation)
    except WebSocketDisconnect:
        return
