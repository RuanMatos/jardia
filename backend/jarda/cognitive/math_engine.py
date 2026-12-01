"""Motor Matemático do Neurônio Digital (Seção 2): Valência, Propagação, Plasticidade, Inibição Lateral e Bissociação."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Sequence, Tuple

from jarda.cognitive.models import (
    AttentionItem,
    AttentionWindow,
    EpistemicType,
    Neuron,
    NeuronStatus,
    Synapse,
)
from jarda.config import CognitiveParams


def logistic(z: float) -> float:
    z_clamped = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z_clamped))


def compute_initial_valence(
    surprise_s: float,
    urgency_u: float,
    impact_i: float,
    noise_r: float,
    params: CognitiveParams,
) -> float:
    """Equação Seção 2.2: r_i(t_0) = sigma(a1*S + a2*U + a3*I - a4*R_noise)."""
    z = (
        params.alpha_1 * surprise_s
        + params.alpha_2 * urgency_u
        + params.alpha_3 * impact_i
        - params.alpha_4 * noise_r
    )
    return float(max(0.0, min(1.0, logistic(z))))


def spread_activation(
    neurons: Sequence[Neuron],
    synapses: Sequence[Synapse],
    similarities: Dict[str, float],
    params: CognitiveParams,
    now_ts: float | None = None,
) -> Dict[str, float]:
    """Equação Seção 2.3: Propagação associativa multi-hop com guarda de decaimento temporal e sigmoide."""
    t_now = now_ts if now_ts is not None else time.time()
    active_neurons = {
        n.id: n for n in neurons if n.status not in (NeuronStatus.INVALIDATED, NeuronStatus.PRUNED)
    }
    if not active_neurons:
        return {}

    incoming: Dict[str, List[Synapse]] = {}
    for syn in synapses:
        if syn.source_id in active_neurons and syn.target_id in active_neurons:
            incoming.setdefault(syn.target_id, []).append(syn)

    prev_act: Dict[str, float] = {}
    for nid, n in active_neurons.items():
        dt_norm = max(0.0, (t_now - n.last_activated_at) / max(1.0, params.dt_unit_seconds))
        # Guarda numérica: impede fator de decaimento negativo para intervalos longos entre sessões
        decay_factor = max(0.0, 1.0 - min(1.0, n.decay_rate * dt_norm))
        prev_act[nid] = decay_factor * n.activation

    curr_act: Dict[str, float] = dict(prev_act)
    hops = max(1, params.propagation_hops)
    for hop in range(hops):
        next_act: Dict[str, float] = {}
        damping = 1.0 if hop == 0 else (params.propagation_damping ** hop)
        for nid in active_neurons:
            syn_input = sum(s.weight_e * curr_act.get(s.source_id, 0.0) for s in incoming.get(nid, []))
            ctx_sim = similarities.get(nid, 0.0)
            a_tilde = prev_act[nid] + damping * syn_input + params.beta_ctx * ctx_sim
            next_act[nid] = logistic(params.kappa * (a_tilde - params.theta_act))
        curr_act = next_act

    for nid, val in curr_act.items():
        active_neurons[nid].activation = round(float(val), 6)
        if val >= 0.30:
            active_neurons[nid].last_activated_at = t_now

    return curr_act


def apply_hebbian_reconsolidation(
    neurons: Sequence[Neuron],
    synapses: Sequence[Synapse],
    activated_ids: Sequence[str],
    utility_u: float,
    params: CognitiveParams,
    now_ts: float | None = None,
) -> Tuple[List[Neuron], List[Synapse]]:
    """Equação Seção 2.3: Plasticidade Hebbiana + decaimento tipo Oja na reconsolidação."""
    t_now = now_ts if now_ts is not None else time.time()
    u_clamped = max(-1.0, min(1.0, float(utility_u)))
    active_set = set(activated_ids)
    neuron_map = {n.id: n for n in neurons}
    updated_neurons: List[Neuron] = []

    for nid in active_set:
        n = neuron_map.get(nid)
        if n is None or n.status in (NeuronStatus.INVALIDATED, NeuronStatus.PRUNED):
            continue
        delta_w = params.eta_plastic * n.activation * u_clamped - params.lambda_forget * n.weight
        n.weight = round(max(params.w_min, min(params.w_max, n.weight + delta_w)), 6)
        n.last_activated_at = t_now
        # Ajuste suave de confiabilidade se feedback real contradizer ou confirmar
        if u_clamped < -0.5:
            n.confidence = round(max(0.05, n.confidence + 0.08 * u_clamped), 6)
        updated_neurons.append(n)

    syn_map: Dict[Tuple[str, str], Synapse] = {(s.source_id, s.target_id): s for s in synapses}
    updated_synapses: List[Synapse] = []

    # Atualiza sinapses existentes entre nós co-ativados
    for (src, dst), syn in syn_map.items():
        if src in active_set and dst in active_set:
            a_src = neuron_map[src].activation
            a_dst = neuron_map[dst].activation
            delta_e = params.eta_syn * a_src * a_dst * u_clamped
            syn.weight_e = round(max(-1.0, min(1.0, syn.weight_e + delta_e)), 6)
            syn.updated_at = t_now
            updated_synapses.append(syn)

    # Cria sinapses associativas leves entre nós fortemente co-ativados quando u_t > 0
    if u_clamped > 0.15 and len(activated_ids) >= 2:
        ordered = [neuron_map[nid] for nid in activated_ids if nid in neuron_map]
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                n_a, n_b = ordered[i], ordered[j]
                if n_a.activation < 0.45 or n_b.activation < 0.45:
                    continue
                for src, dst in ((n_a.id, n_b.id), (n_b.id, n_a.id)):
                    if (src, dst) not in syn_map:
                        init_e = max(-1.0, min(1.0, params.eta_syn * n_a.activation * n_b.activation * u_clamped))
                        new_syn = Synapse(source_id=src, target_id=dst, weight_e=round(init_e, 6), updated_at=t_now)
                        syn_map[(src, dst)] = new_syn
                        updated_synapses.append(new_syn)

    return updated_neurons, updated_synapses


def select_attention_window(
    neurons: Sequence[Neuron],
    synapses: Sequence[Synapse],
    similarities: Dict[str, float],
    params: CognitiveParams,
) -> AttentionWindow:
    """Equação Seção 2.4: Score P_i(t) com inibição lateral e limite Top-K (K_max = 7)."""
    eligible = {
        n.id: n
        for n in neurons
        if n.status in (NeuronStatus.ACTIVE, NeuronStatus.NEEDS_REVIEW)
    }
    inhibitory_in: Dict[str, List[Synapse]] = {}
    for syn in synapses:
        if syn.weight_e < 0.0 and syn.source_id in eligible and syn.target_id in eligible:
            inhibitory_in.setdefault(syn.target_id, []).append(syn)

    items: List[AttentionItem] = []
    for nid, n in eligible.items():
        penalty = 0.0
        for syn in inhibitory_in.get(nid, []):
            src_act = eligible[syn.source_id].activation
            penalty += src_act * abs(syn.weight_e)
        penalty *= params.mu_conflict

        score_p = n.weight * n.activation * (0.5 + 0.5 * n.confidence) - penalty
        if score_p >= params.tau_sel or similarities.get(nid, 0.0) >= 0.45:
            items.append(
                AttentionItem(
                    neuron=n,
                    selection_score=round(float(score_p), 6),
                    semantic_sim=round(float(similarities.get(nid, 0.0)), 6),
                    conflict_penalty=round(float(penalty), 6),
                )
            )

    items.sort(key=lambda it: it.selection_score, reverse=True)
    top_items = items[: params.k_max]
    top_ids = {it.neuron.id for it in top_items}

    active_conflicts: List[Dict[str, object]] = []
    for syn in synapses:
        if syn.weight_e < 0.0 and (syn.source_id in top_ids or syn.target_id in top_ids):
            if syn.source_id in eligible and syn.target_id in eligible:
                active_conflicts.append(
                    {
                        "source_id": syn.source_id,
                        "target_id": syn.target_id,
                        "weight_e": syn.weight_e,
                        "source_preview": eligible[syn.source_id].content[:80],
                        "target_preview": eligible[syn.target_id].content[:80],
                    }
                )

    return AttentionWindow(items=top_items, active_conflicts=active_conflicts)


def synthesize_bissociations(
    attention_window: AttentionWindow,
    pairwise_sim: Callable[[str, str], float],
    params: CognitiveParams,
) -> List[Dict[str, object]]:
    """Equação Seção 2.5: Síntese combinatória entre neurônios distintos gera HIPOTESE com teto rho_synth."""
    items = attention_window.items
    candidates: List[Dict[str, object]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            n_a = items[i].neuron
            n_b = items[j].neuron
            # Bissociação requer tipos epistêmicos ou origens distintas para cruzar matrizes semânticas
            if n_a.epistemic_type == n_b.epistemic_type and n_a.source_type == n_b.source_type:
                continue
            sim_ab = max(0.0, min(1.0, pairwise_sim(n_a.id, n_b.id)))
            bridge = 0.5 * (items[i].semantic_sim + items[j].semantic_sim)
            score_create = n_a.activation * n_b.activation * (1.0 - sim_ab) * bridge
            if score_create >= params.create_threshold:
                eps_new = round(params.rho_synth * min(n_a.confidence, n_b.confidence), 6)
                candidates.append(
                    {
                        "parent_a_id": n_a.id,
                        "parent_b_id": n_b.id,
                        "epistemic_type": EpistemicType.HIPOTESE.value,
                        "confidence": eps_new,
                        "score_create": round(float(score_create), 6),
                        "proposed_content": f"Hipótese combinatória ligando [{n_a.content[:60]}] e [{n_b.content[:60]}]",
                    }
                )

    candidates.sort(key=lambda c: float(c["score_create"]), reverse=True)
    return candidates[:3]
