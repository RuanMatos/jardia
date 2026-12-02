"""Endpoints REST para controle e monitoramento do loop de autonomia."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/autonomy", tags=["autonomy"])


class AutonomyStartRequest(BaseModel):
    enabled: bool = True


class AutonomyGoalRequest(BaseModel):
    goal: str
    priority: float = 0.7


class AutonomyFeedbackRequest(BaseModel):
    action_timestamp: float
    utility: float  # -1.0 a 1.0
    note: str = ""


def _get_orch(request: Request):
    return request.app.state.orchestrator


@router.get("/status")
async def get_autonomy_status(request: Request):
    """Retorna status atual do loop autônomo."""
    orch = _get_orch(request)
    return orch.get_autonomous_status()


@router.post("/start")
async def start_autonomy(req: AutonomyStartRequest, request: Request):
    """Inicia o loop de raciocínio autônomo."""
    orch = _get_orch(request)
    if req.enabled:
        started = orch.start_autonomous_loop()
        return {"started": started, "status": orch.get_autonomous_status()}
    else:
        stopped = orch.stop_autonomous_loop()
        return {"stopped": stopped, "status": orch.get_autonomous_status()}


@router.post("/stop")
async def stop_autonomy(request: Request):
    """Para o loop de raciocínio autônomo."""
    orch = _get_orch(request)
    stopped = orch.stop_autonomous_loop()
    return {"stopped": stopped, "status": orch.get_autonomous_status()}


@router.get("/activity")
async def get_autonomy_activity(limit: int = 50, request: Request = None):
    """Retorna log de atividades autônomas recentes."""
    orch = _get_orch(request)
    return {"activity": orch.get_autonomous_activity(limit)}


@router.post("/goal")
async def set_autonomy_goal(req: AutonomyGoalRequest, request: Request):
    """Define um objetivo de alto nível para o agente autônomo perseguir."""
    orch = _get_orch(request)
    goal_id = await orch.add_autonomous_goal(req.goal, req.priority)
    return {"goal_set": True, "goal_id": goal_id, "goal": req.goal, "priority": req.priority}


@router.post("/feedback")
async def autonomy_feedback(req: AutonomyFeedbackRequest, request: Request):
    """Feedback humano em ação autônoma (ajusta pesos hebbianos)."""
    orch = _get_orch(request)
    # Encontra a ação no log
    activity = orch.get_autonomous_activity(limit=200)
    target_action = None
    for act in reversed(activity):
        if abs(act.get("timestamp", 0) - req.action_timestamp) < 1.0:
            target_action = act
            break

    if not target_action:
        raise HTTPException(status_code=404, detail="Ação não encontrada no log recente")

    # Aplica feedback hebbiano nos neurônios criados pela ação
    neuron_ids = target_action.get("created_neurons", [])
    if neuron_ids:
        result = await orch.apply_feedback(
            turn_id=None,
            neuron_ids=neuron_ids,
            utility_u=max(-1.0, min(1.0, req.utility)),
            note=f"Autonomy feedback: {req.note}",
        )
        return {"feedback_applied": True, "updated_neurons": result["updated_neurons"], "neuron_ids": neuron_ids}

    return {"feedback_applied": False, "reason": "Nenhum neurônio associado à ação"}