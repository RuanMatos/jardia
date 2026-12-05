"""Rotas de Governança, Rede Default-Deny, Kill Switch, Aprovações, Consolidação e Hub MCP."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from jarda.cognitive.models import NetworkMode
from jarda.config import CognitiveParams

router = APIRouter(tags=["governance"])


class NetworkModeRequest(BaseModel):
    mode: NetworkMode


class DomainACLRequest(BaseModel):
    domain: str
    policy: str  # ALLOW | BLOCK


class KillSwitchRequest(BaseModel):
    active: bool


class ApprovalDecisionRequest(BaseModel):
    approved: bool


class MCPServerRegisterRequest(BaseModel):
    name: str
    spec: Dict[str, Any]


class WebSearchRequest(BaseModel):
    query: str
    max_results: int = 5
    approved_override: bool = False


class OllamaModelRequest(BaseModel):
    model: str


@router.get("/api/governance/status")
async def get_status(request: Request):
    orch = request.app.state.orchestrator
    ollama_health = await orch.ollama.health()
    gemini_health = await orch.gemini.health()
    neurons = await orch.store.list_neurons(include_invalidated=False)
    synapses = await orch.store.list_synapses()
    acl = await orch.store.get_domain_acl()
    pending_ep = await orch.store.list_pending_episodic()

    return {
        "network_mode": orch.governance.network_mode.value,
        "kill_switch_active": orch.governance.kill_switch_active,
        "ollama": ollama_health,
        "gemini": gemini_health,
        "embedder_mode": orch.embedder.mode,
        "vector_index": {
            "backend": orch.vector_index.backend_name,
            "count": orch.vector_index.size(),
        },
        "l1_cache": orch.l1_cache.stats(),
        "fatigue": orch.pre_request.current_fatigue(orch.params),
        "total_pre_calls": orch.pre_request.total_calls_emitted,
        "pending_episodic_count": len(pending_ep),
        "active_learning_queue": orch.lifelong.build_active_learning_queue(neurons, synapses),
        "icm_surprise_history": orch.icm.history[-20:],
        "domain_acl": acl,
        "pending_approvals": [a.model_dump() for a in orch.governance.list_pending()],
        "mcp_servers": orch.mcp_hub.list_servers(),
        "recent_audit": orch.audit_log.read_recent(limit=40),
        "params": orch.params.model_dump(),
    }


@router.post("/api/governance/network-mode")
async def set_network_mode(req: NetworkModeRequest, request: Request):
    orch = request.app.state.orchestrator
    orch.governance.set_network_mode(req.mode)
    orch.audit_log.append("network_mode_changed", {"mode": req.mode.value})
    return {"network_mode": req.mode.value}


@router.post("/api/governance/domain-acl")
async def set_domain_acl(req: DomainACLRequest, request: Request):
    orch = request.app.state.orchestrator
    policy = req.policy.upper()
    if policy not in ("ALLOW", "BLOCK"):
        raise HTTPException(status_code=400, detail="Policy deve ser ALLOW ou BLOCK.")
    await orch.store.set_domain_policy(req.domain, policy)
    acl = await orch.store.get_domain_acl()
    orch.governance.sync_domain_acl(acl["allowed"], acl["blocked"])
    orch.audit_log.append("domain_acl_updated", {"domain": req.domain, "policy": policy})
    return acl


@router.post("/api/governance/kill-switch")
async def toggle_kill_switch(req: KillSwitchRequest, request: Request):
    orch = request.app.state.orchestrator
    orch.governance.set_kill_switch(req.active)
    orch.audit_log.append("kill_switch_toggled", {"active": req.active})
    return {"kill_switch_active": orch.governance.kill_switch_active}


@router.post("/api/governance/consolidate")
async def run_consolidation(request: Request):
    orch = request.app.state.orchestrator
    if orch.governance.kill_switch_active:
        raise HTTPException(status_code=423, detail="Kill Switch ativo: escrita persistente bloqueada.")
    res = await orch.lifelong.run_batch_consolidation(
        store=orch.store,
        vector_index=orch.vector_index,
        l1_cache=orch.l1_cache,
        personality=orch.personality,
        embedder=orch.embedder,
        params=orch.params,
    )
    orch.audit_log.append("batch_consolidation", res)
    return res


@router.post("/api/governance/snapshot")
async def export_snapshot(request: Request):
    orch = request.app.state.orchestrator
    neurons = [n.model_dump() for n in await orch.store.list_neurons(include_invalidated=True)]
    synapses = [s.model_dump() for s in await orch.store.list_synapses()]
    lineage = [e.model_dump() for e in await orch.store.list_lineage()]
    path = orch.audit_log.export_snapshot(neurons, synapses, lineage)
    return {"exported": True, "path": path.as_posix(), "neuron_count": len(neurons)}


@router.post("/api/governance/approvals/{approval_id}")
async def decide_approval(approval_id: str, req: ApprovalDecisionRequest, request: Request):
    orch = request.app.state.orchestrator
    item = orch.governance.resolve_approval(approval_id, req.approved)
    if item is None:
        raise HTTPException(status_code=404, detail="Solicitação não encontrada.")

    execution_result: Dict[str, Any] = {"executed": False}
    if req.approved:
        if item.category == "file_edit":
            execution_result = orch.programmer.apply_approved_file_write(item.payload)
        elif item.category == "command":
            execution_result = orch.programmer.run_command(str(item.payload["command"]), approved_override=True)
        elif item.category == "web_fetch":
            action = item.payload.get("action")
            if action == "search":
                execution_result = await orch.web_tools.search(str(item.payload["query"]), approved_override=True)
            elif action == "fetch_url":
                execution_result = await orch.web_tools.fetch_url(str(item.payload["url"]), approved_override=True)
        elif item.category == "mcp_tool":
            execution_result = await orch.mcp_hub.call_tool(
                server_name=str(item.payload["server_name"]),
                tool_name=str(item.payload["tool_name"]),
                arguments=dict(item.payload.get("arguments", {})),
                approved_override=True,
            )

    orch.audit_log.append(
        "approval_resolved",
        {"approval_id": approval_id, "approved": req.approved, "category": item.category},
    )
    return {"approval": item.model_dump(), "execution": execution_result}


@router.post("/api/params")
async def update_params(new_params: CognitiveParams, request: Request):
    orch = request.app.state.orchestrator
    orch.params = new_params
    orch.settings.cognitive = new_params
    orch.audit_log.append("cognitive_params_updated", new_params.model_dump())
    return {"ok": True, "params": orch.params.model_dump()}


@router.post("/api/governance/web-search")
async def direct_web_search(req: WebSearchRequest, request: Request):
    orch = request.app.state.orchestrator
    return await orch.web_tools.search(
        query=req.query,
        max_results=req.max_results,
        approved_override=req.approved_override,
    )


@router.post("/api/governance/ollama-model")
async def set_ollama_model(req: OllamaModelRequest, request: Request):
    model = req.model.strip()
    if not model:
        raise HTTPException(status_code=400, detail="Nome do modelo não pode ser vazio.")
    orch = request.app.state.orchestrator
    orch.ollama.model = model
    orch.settings.ollama_model = model
    orch.audit_log.append("ollama_model_changed", {"model": model})
    return {"configured_model": model, "ollama": await orch.ollama.health()}


@router.get("/api/mcp/connectors")
async def list_mcp_connectors(request: Request):
    orch = request.app.state.orchestrator
    return {"servers": orch.mcp_hub.list_servers()}


@router.post("/api/mcp/connectors")
async def upsert_mcp_connector(req: MCPServerRegisterRequest, request: Request):
    orch = request.app.state.orchestrator
    servers = orch.mcp_hub.upsert_server(req.name, req.spec)
    return {"servers": servers}


@router.post("/api/mcp/connectors/{name}/discover")
async def discover_mcp_tools(name: str, request: Request):
    orch = request.app.state.orchestrator
    return await orch.mcp_hub.discover_tools(name)


# Phase 1: Fatigue history endpoint
@router.get("/api/governance/fatigue-history")
async def get_fatigue_history(request: Request, limit: int = 50):
    orch = request.app.state.orchestrator
    history = orch.get_fatigue_history(limit)
    trend = orch.get_fatigue_trend()
    return {
        "history": history,
        "trend": trend,
        "count": len(history)
    }
