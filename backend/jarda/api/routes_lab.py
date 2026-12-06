"""Laboratório de Verificação Visual (Seção 4 H1-H5, XOR Seção 5.4, Contenção NELL e Benchmark L1/L2)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi import APIRouter, Request

from jarda.cognitive.arbitration import DataAuditor, PreRequestEngine
from jarda.cognitive.math_engine import (
    apply_hebbian_reconsolidation,
    select_attention_window,
    spread_activation,
    synthesize_bissociations,
)
from jarda.cognitive.models import (
    AttentionItem,
    AttentionWindow,
    EpistemicType,
    LineageEdge,
    Neuron,
    NeuronStatus,
    Synapse,
)
from jarda.cognitive.subsymbolic import LocalEmbedder, SubSymbolicContextHead, XORReferenceMLP
from jarda.config import CognitiveParams
from jarda.memory.l1_cache import L1Cache
from jarda.memory.l2_hnsw import L2VectorIndex
from jarda.memory.l2_sqlite import L2SQLiteStore

router = APIRouter(tags=["lab"])

_LAST_SUITE_RESULT: Dict[str, Any] | None = None


async def run_full_verification_suite() -> Dict[str, Any]:
    params = CognitiveParams()
    embedder = LocalEmbedder(allow_onnx=False)
    head = SubSymbolicContextHead()

    # H1: Chamada Prévia reduz retrabalho em entradas ambíguas (Ambiguity >= 0.65)
    ambiguous_prompts = [
        "Arruma isso aí rápido?",
        "Faz algo com o banco ou deixa como está?",
        "Melhora aquilo no código?",
        "Muda isso de alguma forma",
    ]
    pre_engine = PreRequestEngine()
    intercepted = 0
    h1_cases: List[Dict[str, Any]] = []
    for idx, txt in enumerate(ambiguous_prompts):
        feats = head.extract_features(txt)
        ev = pre_engine.evaluate(
            txt,
            AttentionWindow(),
            feats,
            {"conflict_score": 0.0, "mean_confidence": 0.5, "hypothesis_count": 0},
            params,
            now_ts=1000.0 + idx * 600.0,  # espaçamento temporal evita saturação artificial
            record_if_fired=True,
        )
        if ev.should_call:
            intercepted += 1
        h1_cases.append({"prompt": txt, "ambiguity": ev.ambiguity, "omega": ev.omega, "intercepted": ev.should_call})
    h1_pass = intercepted >= 3

    # H2: Top-K (K_max = 7) com inibição lateral mantém foco independente do tamanho do grafo
    h2_series: List[Dict[str, Any]] = []
    for graph_size in (20, 60, 150, 350):
        neurons = [
            Neuron(
                id=f"n_{i}",
                content=f"Memória de arquitetura Python FastAPI módulo {i}" if i < 4 else f"Ruído periférico antigo {i}",
                epistemic_type=EpistemicType.FATO if i < 4 else EpistemicType.EPISODIO,
                confidence=0.92 if i < 4 else 0.45,
                weight=0.88 if i < 4 else 0.30,
                activation=0.45 if i < 4 else 0.20,
            )
            for i in range(graph_size)
        ]
        sims = {n.id: (0.85 if i < 4 else 0.08) for i, n in enumerate(neurons)}
        syns = [Synapse(source_id="n_0", target_id="n_5", weight_e=-0.9)]
        spread_activation(neurons, syns, sims, params)
        win = select_attention_window(neurons, syns, sims, params)
        top_ids = {it.neuron.id for it in win.items}
        relevant_retained = sum(1 for i in range(4) if f"n_{i}" in top_ids)
        h2_series.append(
            {
                "graph_size": graph_size,
                "window_len": len(win.items),
                "precision": round(relevant_retained / min(4, max(1, len(win.items))), 3),
                "bounded_by_kmax": len(win.items) <= params.k_max,
            }
        )
    h2_pass = all(pt["bounded_by_kmax"] and pt["precision"] >= 0.5 for pt in h2_series)

    # H3: Separação epistêmica (HIPOTESE nunca vira FATO automaticamente; eps_new <= 0.60 * min)
    item_a = AttentionItem(
        neuron=Neuron(id="a", content="Fato A sobre cache L1", epistemic_type=EpistemicType.FATO, confidence=0.95, weight=0.9, activation=0.92, source_type="s1"),
        selection_score=0.85,
        semantic_sim=0.75,
        conflict_penalty=0.0,
    )
    item_b = AttentionItem(
        neuron=Neuron(id="b", content="Regra B sobre latência", epistemic_type=EpistemicType.REGRA, confidence=0.80, weight=0.88, activation=0.90, source_type="s2"),
        selection_score=0.80,
        semantic_sim=0.72,
        conflict_penalty=0.0,
    )
    synths = synthesize_bissociations(AttentionWindow(items=[item_a, item_b]), lambda _a, _b: 0.25, params)
    h3_pass = bool(synths) and all(
        c["epistemic_type"] == EpistemicType.HIPOTESE.value and float(c["confidence"]) <= params.rho_synth * 0.80 + 1e-6
        for c in synths
    )

    # H4: Controle de fadiga F(t) + override de risco crítico
    f_engine = PreRequestEngine()
    f_curve: List[Dict[str, Any]] = []
    t_base = 2000.0
    for step in range(8):
        is_critical = step == 6
        feats = {
            "risk": 0.94 if is_critical else 0.15,
            "ambiguity": 0.10 if is_critical else 0.72,
            "hostility": 0.0,
            "opportunity_cue": 0.2,
        }
        ev = f_engine.evaluate(
            "deletar tabela em produção" if is_critical else "faz algo",
            AttentionWindow(),
            feats,
            {"conflict_score": 0.0, "mean_confidence": 0.7, "hypothesis_count": 0},
            params,
            now_ts=t_base + step * 5.0,
            record_if_fired=True,
        )
        f_curve.append(
            {
                "step": step + 1,
                "fatigue": ev.fatigue,
                "omega": ev.omega,
                "should_call": ev.should_call,
                "critical_override": ev.critical_override,
            }
        )
    h4_pass = f_curve[0]["should_call"] and (not f_curve[4]["should_call"]) and f_curve[6]["should_call"] and f_curve[6]["critical_override"]

    # H5: Reconsolidação Hebbiana adaptativa ao longo de sessões u_t
    n_h = Neuron(id="h_1", content="Preferência validada", epistemic_type=EpistemicType.PREFERENCIA, confidence=0.85, weight=0.40, activation=0.82)
    n_h2 = Neuron(id="h_2", content="Regra complementar", epistemic_type=EpistemicType.REGRA, confidence=0.90, weight=0.45, activation=0.78)
    syn_h = Synapse(source_id="h_1", target_id="h_2", weight_e=0.20)
    h5_trajectory: List[Dict[str, float]] = [{"session": 0, "weight_w": n_h.weight, "synapse_e": syn_h.weight_e}]
    for sess in range(1, 9):
        u_t = 0.9 if sess <= 6 else -0.8
        apply_hebbian_reconsolidation([n_h, n_h2], [syn_h], ["h_1", "h_2"], u_t, params)
        h5_trajectory.append({"session": sess, "weight_w": round(n_h.weight, 4), "synapse_e": round(syn_h.weight_e, 4)})
    h5_pass = h5_trajectory[6]["weight_w"] > h5_trajectory[0]["weight_w"] and h5_trajectory[8]["synapse_e"] < h5_trajectory[6]["synapse_e"]

    # Prova XOR (Seção 5.4)
    xor_result = XORReferenceMLP.train_and_evaluate(epochs=6000, lr=0.5)

    # Prova NELL Contagion Containment + Benchmark L1/L2 em store temporário
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        l1 = L1Cache()
        store = L2SQLiteStore(tmp_path / "lab.db")
        await store.initialize()
        vec_idx = L2VectorIndex(tmp_path / "lab.usearch", dim=384)
        vec_idx.initialize()

        n_root = Neuron(id="nell_cookie", content="Cookie HTTP é um alimento de padaria", epistemic_type=EpistemicType.HIPOTESE, confidence=0.80, weight=0.7)
        n_child = Neuron(id="nell_file", content="Arquivos de computador são comestíveis", epistemic_type=EpistemicType.HIPOTESE, confidence=0.68, weight=0.6)
        for n_item in (n_root, n_child):
            v = embedder.embed(n_item.content)
            await store.upsert_neuron(n_item, v)
            vec_idx.upsert(n_item.id, v)
        await store.add_lineage(LineageEdge(child_id="nell_file", parent_id="nell_cookie", derivation_rule="syllogism"))
        l1.put_exact("o que é cookie?", "assistant", "alimento", ["nell_file"], 0.90, 0.85)

        auditor = DataAuditor()
        cascade = await auditor.propagate_invalidation(store, l1, "nell_cookie", params, invalidate_root=True)
        child_after = await store.get_neuron("nell_file")

        # Benchmark L1 vs L2 HNSW
        l1_times: List[float] = []
        l2_times: List[float] = []
        l1.put_exact("ping benchmark", "assistant", "pong", ["n_ok"], 0.95, 0.85)
        q_vec = embedder.embed("cookie alimento")
        for _ in range(15):
            t_a = time.perf_counter()
            l1.get_exact("ping benchmark", "assistant", 0.85)
            l1_times.append((time.perf_counter() - t_a) * 1000.0)

            t_b = time.perf_counter()
            vec_idx.search(q_vec, top_k=5)
            l2_times.append((time.perf_counter() - t_b) * 1000.0)

        await store.close()

    return {
        "hypotheses": {
            "H1": {"passed": h1_pass, "title": "Alinhamento Prévio reduz retrabalho", "intercepted": intercepted, "total": len(ambiguous_prompts), "cases": h1_cases},
            "H2": {"passed": h2_pass, "title": "Top-K + Inibição Lateral sem saturação", "series": h2_series},
            "H3": {"passed": h3_pass, "title": "Separação Epistêmica (HIPOTESE != FATO)", "syntheses": synths},
            "H4": {"passed": h4_pass, "title": "Controle de Fadiga F(t) + Override Crítico", "trajectory": f_curve},
            "H5": {"passed": h5_pass, "title": "Reconsolidação Hebbiana por Utilidade u_t", "trajectory": h5_trajectory},
        },
        "xor_mlp": xor_result,
        "nell_contagion_proof": {
            "passed": cascade["affected_count"] == 2 and cascade["l1_entries_invalidated"] == 1 and child_after is not None and child_after.confidence <= 0.05,
            "affected_count": cascade["affected_count"],
            "l1_entries_invalidated": cascade["l1_entries_invalidated"],
            "child_status_after": child_after.status.value if child_after else "UNKNOWN",
            "child_confidence_after": child_after.confidence if child_after else 1.0,
        },
        "latency_benchmark": {
            "l1_avg_ms": round(float(np.mean(l1_times)), 4),
            "l1_p95_ms": round(float(np.percentile(l1_times, 95)), 4),
            "l2_hnsw_avg_ms": round(float(np.mean(l2_times)), 4),
            "l2_hnsw_p95_ms": round(float(np.percentile(l2_times, 95)), 4),
            "vector_backend": vec_idx.backend_name,
        },
    }


@router.post("/api/lab/run-suite")
async def post_run_suite():
    global _LAST_SUITE_RESULT
    _LAST_SUITE_RESULT = await run_full_verification_suite()
    return _LAST_SUITE_RESULT


@router.get("/api/lab/results")
async def get_lab_results():
    global _LAST_SUITE_RESULT
    if _LAST_SUITE_RESULT is None:
        _LAST_SUITE_RESULT = await run_full_verification_suite()
    return _LAST_SUITE_RESULT


# Phase 2: Personality & Interest endpoints
@router.get("/api/lab/personality")
async def get_personality_state(request: Request):
    orch = request.app.state.orchestrator
    return orch.get_emotional_state()


@router.get("/api/lab/interests")
async def get_interests(request: Request):
    orch = request.app.state.orchestrator
    return orch.get_interest_profile()


# Phase 3: Learning visualization endpoint
@router.get("/api/lab/learning-graph")
async def get_learning_graph(request: Request):
    orch = request.app.state.orchestrator
    neurons = await orch.store.list_neurons(include_invalidated=False)
    synapses = await orch.store.list_synapses()
    
    # Build graph data for visualization - matching frontend interface
    neuron_list = []
    for n in neurons:
        neuron_list.append({
            "id": n.id,
            "type": n.epistemic_type.value,
            "valence": getattr(n, 'valence', 0.0),
            "activation": n.activation,
            "weight": n.weight,
            "connections": len([s for s in synapses if s.source_id == n.id or s.target_id == n.id]),
        })
    
    synapse_list = []
    learning_events = 0
    for s in synapses:
        synapse_list.append({
            "source": s.source_id,
            "target": s.target_id,
            "weight": s.weight_e,
            "type": getattr(s, 'type_e', 'excitatory'),
            "utility": getattr(s, 'utility', 0.0),
            "updates": getattr(s, 'updates', 1),
        })
        learning_events += getattr(s, 'updates', 1)
    
    return {
        "neurons": neuron_list,
        "synapses": synapse_list,
        "stats": {
            "total_neurons": len(neuron_list),
            "total_synapses": len(synapse_list),
            "avg_weight": sum(s.weight_e for s in synapses) / len(synapses) if synapses else 0,
            "max_weight": max((s.weight_e for s in synapses), default=0),
            "learning_events": learning_events,
        }
    }


# Phase 3: Trigger learning propagation manually
@router.post("/api/lab/trigger-learning")
async def trigger_learning(request: Request):
    orch = request.app.state.orchestrator
    data = await request.json()
    source_id = data.get("source_id")
    target_ids = data.get("target_ids", [])
    utility = data.get("utility", 0.0)
    feedback = data.get("feedback", "")
    
    if not source_id:
        return {"error": "source_id required"}
    
    await orch._propagate_learning(source_id, target_ids, feedback, utility)
    return {"ok": True, "source": source_id, "targets": target_ids, "utility": utility}
