"""Rotas do Grafo de Neurônios Digitais, Proveniência (Lineage) e Controles Human-in-the-Loop."""

from __future__ import annotations

import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from jarda.cognitive.models import EpistemicType, NeuronStatus, Synapse

router = APIRouter(tags=["graph"])


class AddNeuronRequest(BaseModel):
    content: str
    epistemic_type: EpistemicType = EpistemicType.HIPOTESE
    confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    parent_ids: Optional[List[str]] = None


class PromoteNeuronRequest(BaseModel):
    new_confidence: float = Field(default=0.92, ge=0.5, le=1.0)


class InvalidateNeuronRequest(BaseModel):
    invalidate_completely: bool = True
    new_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SynapseUpsertRequest(BaseModel):
    source_id: str
    target_id: str
    weight_e: float = Field(ge=-1.0, le=1.0)


@router.get("/api/graph")
async def get_graph(request: Request):
    orch = request.app.state.orchestrator
    neurons = await orch.store.list_neurons(include_invalidated=True)
    synapses = await orch.store.list_synapses()
    lineage = await orch.store.list_lineage()
    # Compute attention window for current context
    _, _, window, _ = await orch._compute_context_window("", persist_activations=False)
    return {
        "neurons": [n.model_dump() for n in neurons],
        "synapses": [s.model_dump() for s in synapses],
        "lineage": [e.model_dump() for e in lineage],
        "hot_activations": orch.l1_cache.hot_activations,
        "attention_window": window.model_dump(),
    }


@router.post("/api/graph/reset")
async def reset_graph(request: Request):
    orch = request.app.state.orchestrator
    return await orch.reset_neural_network()


@router.post("/api/neurons")
async def create_neuron(req: AddNeuronRequest, request: Request):
    orch = request.app.state.orchestrator
    neuron = await orch.add_manual_neuron(
        content=req.content,
        epistemic_type=req.epistemic_type,
        confidence=req.confidence,
        parent_ids=req.parent_ids,
    )
    return neuron.model_dump()


@router.get("/api/neurons/{neuron_id}/lineage")
async def get_neuron_lineage(neuron_id: str, request: Request):
    orch = request.app.state.orchestrator
    neuron = await orch.store.get_neuron(neuron_id)
    if neuron is None:
        raise HTTPException(status_code=404, detail="Neurônio não encontrado.")
    tree = await orch.store.get_lineage_subgraph(neuron_id)
    return {"neuron": neuron.model_dump(), **tree}


@router.post("/api/neurons/{neuron_id}/promote")
async def promote_neuron(neuron_id: str, req: PromoteNeuronRequest, request: Request):
    """Promoção explícita Human-in-the-Loop (HIPOTESE -> FATO) respeitando H3."""
    orch = request.app.state.orchestrator
    neuron = await orch.store.get_neuron(neuron_id)
    if neuron is None:
        raise HTTPException(status_code=404, detail="Neurônio não encontrado.")
    neuron.epistemic_type = EpistemicType.FATO
    neuron.confidence = float(req.new_confidence)
    neuron.status = NeuronStatus.ACTIVE
    neuron.weight = min(1.0, max(neuron.weight, 0.78))
    await orch.store.upsert_neuron(neuron)
    orch.audit_log.append(
        "hitl_promote_fact",
        {"neuron_id": neuron.id, "new_confidence": neuron.confidence},
    )
    return neuron.model_dump()


@router.post("/api/neurons/{neuron_id}/invalidate")
async def invalidate_neuron(neuron_id: str, req: InvalidateNeuronRequest, request: Request):
    orch = request.app.state.orchestrator
    try:
        result = await orch.data_auditor.propagate_invalidation(
            store=orch.store,
            l1_cache=orch.l1_cache,
            root_neuron_id=neuron_id,
            params=orch.params,
            invalidate_root=req.invalidate_completely,
            new_confidence=req.new_confidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    orch.audit_log.append("hitl_invalidation_cascade", result)
    return result


@router.post("/api/synapses")
async def upsert_synapse(req: SynapseUpsertRequest, request: Request):
    orch = request.app.state.orchestrator
    syn = Synapse(
        source_id=req.source_id,
        target_id=req.target_id,
        weight_e=req.weight_e,
        updated_at=time.time(),
    )
    await orch.store.upsert_synapse(syn)
    orch.audit_log.append("hitl_synapse_upsert", syn.model_dump())
    return syn.model_dump()


@router.delete("/api/synapses")
async def delete_synapse(source_id: str, target_id: str, request: Request):
    orch = request.app.state.orchestrator
    await orch.store.delete_synapse(source_id, target_id)
    orch.audit_log.append("hitl_synapse_pruned", {"source_id": source_id, "target_id": target_id})
    return {"pruned": True, "source_id": source_id, "target_id": target_id}
