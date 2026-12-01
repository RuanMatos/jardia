"""Servidor MCP (mcp 2.x MCPServer) expondo o cérebro Visão + Data + Neurônio Digital e MCP App visual."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from jarda.cognitive.models import AgentRole, EpistemicType
from jarda.config import Settings
from jarda.runtime.orchestrator import JardaOrchestrator

APP_URI = "ui://jarda/inspector.html"
PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Jarda Brain"},
            {"type": "global", "title": "Jarda Brain"},
        ]
    },
}

mcp = MCPServer("jarda-brain")
_ORCHESTRATOR: Optional[JardaOrchestrator] = None
_ORCH_LOCK = asyncio.Lock()


async def _get_orch() -> JardaOrchestrator:
    global _ORCHESTRATOR
    async with _ORCH_LOCK:
        if _ORCHESTRATOR is None:
            settings = Settings()
            orch = JardaOrchestrator(settings, allow_onnx=False)
            await orch.initialize(seed_if_empty=True)
            _ORCHESTRATOR = orch
    return _ORCHESTRATOR


@mcp.tool(
    name="jarda_open_inspector",
    title="Jarda Brain Inspector",
    description="Abre o inspetor visual do grafo Visão + Data + Neurônio Digital no painel do Antigravity.",
    meta=PANE_META,
    structured_output=True,
)
async def jarda_open_inspector() -> Dict[str, Any]:
    """Retorna snapshot estruturado do grafo e métricas cognitivas para renderização no MCP App."""
    orch = await _get_orch()
    neurons = await orch.store.list_neurons(include_invalidated=True)
    synapses = await orch.store.list_synapses()
    return {
        "network_mode": orch.governance.network_mode.value,
        "kill_switch_active": orch.governance.kill_switch_active,
        "fatigue": orch.pre_request.current_fatigue(orch.params),
        "l1_cache": orch.l1_cache.stats(),
        "neurons": [n.model_dump() for n in neurons[:40]],
        "synapses": [s.model_dump() for s in synapses[:80]],
    }


@mcp.tool(
    name="jarda_pre_check",
    title="Triagem Pré-Requisição Visão + Data",
    description="Avalia risco, ambiguidade, oportunidade, conflitos (e_ji < 0) e Omega(t) antes de executar uma tarefa.",
    meta={"ui": {"resourceUri": APP_URI}},
    structured_output=True,
)
async def jarda_pre_check(prompt: str, role_mode: str = "assistant") -> Dict[str, Any]:
    orch = await _get_orch()
    try:
        role = AgentRole(role_mode)
    except ValueError:
        role = AgentRole.ASSISTANT
    ev = await orch.evaluate_draft(prompt, role)
    neurons = await orch.store.list_neurons(include_invalidated=False)
    synapses = await orch.store.list_synapses()
    return {
        "evaluation": ev,
        "neurons": [n.model_dump() for n in neurons[:30]],
        "synapses": [s.model_dump() for s in synapses[:60]],
    }


@mcp.tool(
    name="jarda_query_memory",
    title="Consultar Memória Associativa",
    description="Propaga ativação no grafo de Neurônios Digitais e retorna a Janela de Atenção Top-K (A_t).",
    structured_output=True,
)
async def jarda_query_memory(query: str) -> Dict[str, Any]:
    orch = await _get_orch()
    _, _, window, audit = await orch._compute_context_window(query, persist_activations=False)
    return {
        "attention_window": window.model_dump(),
        "data_audit": audit,
    }


@mcp.tool(
    name="jarda_add_neuron",
    title="Adicionar Neurônio Digital",
    description="Insere um novo neurônio epistêmico (FATO, REGRA, HIPOTESE, PREFERENCIA ou EPISODIO) no grafo do Jarda.",
    structured_output=True,
)
async def jarda_add_neuron(
    content: str,
    epistemic_type: str = "HIPOTESE",
    confidence: float = 0.55,
    parent_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    orch = await _get_orch()
    try:
        ep = EpistemicType(epistemic_type.upper())
    except ValueError:
        ep = EpistemicType.HIPOTESE
    neuron = await orch.add_manual_neuron(content=content, epistemic_type=ep, confidence=confidence, parent_ids=parent_ids)
    return neuron.model_dump()


@mcp.tool(
    name="jarda_feedback_utility",
    title="Reconsolidação Hebbiana",
    description="Aplica retorno de utilidade u_t em [-1, 1] aos neurônios especificados para atualizar w_i e e_ji.",
    structured_output=True,
)
async def jarda_feedback_utility(neuron_ids: List[str], utility_u: float, note: str = "") -> Dict[str, Any]:
    orch = await _get_orch()
    return await orch.apply_feedback(turn_id=None, neuron_ids=neuron_ids, utility_u=utility_u, note=note)


@mcp.resource(
    APP_URI,
    name="Jarda Brain Inspector",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def inspector_html() -> str:
    html_path = Path(__file__).resolve().with_name("app_ui.html")
    return html_path.read_text(encoding="utf-8")


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
