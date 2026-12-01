"""Arbitragem Visão + Data, Chamada Prévia C_pre e Contenção de Contágio Epistêmico (Seções 1, 3 e 9.3)."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from jarda.cognitive.models import (
    AttentionWindow,
    EpistemicType,
    Neuron,
    NeuronStatus,
    PreCallEvaluation,
    PreCallMessage,
    PreCallType,
)
from jarda.config import CognitiveParams
from jarda.memory.l1_cache import L1Cache
from jarda.memory.l2_sqlite import L2SQLiteStore


class DataAuditor:
    """Módulo DATA: Integridade epistêmica, detecção de conflitos e contenção de contágio."""

    def audit_attention_window(self, window: AttentionWindow, params: CognitiveParams) -> Dict[str, Any]:
        facts_and_rules: List[Neuron] = []
        hypotheses: List[Neuron] = []
        needs_review: List[Neuron] = []

        for item in window.items:
            n = item.neuron
            if n.status == NeuronStatus.NEEDS_REVIEW:
                needs_review.append(n)
            if n.epistemic_type == EpistemicType.HIPOTESE:
                hypotheses.append(n)
            elif n.epistemic_type in (EpistemicType.FATO, EpistemicType.REGRA, EpistemicType.PREFERENCIA):
                facts_and_rules.append(n)

        mean_conf = (
            sum(it.neuron.confidence for it in window.items) / len(window.items)
            if window.items
            else 0.35
        )

        # Conflito ponderado pela força da aresta negativa e confiança dos nós envolvidos
        neuron_by_id = {it.neuron.id: it.neuron for it in window.items}
        conflict_score = 0.0
        for c in window.active_conflicts:
            src = neuron_by_id.get(str(c["source_id"]))
            dst = neuron_by_id.get(str(c["target_id"]))
            eps_pair = min(src.confidence if src else 0.5, dst.confidence if dst else 0.5)
            conflict_score = max(conflict_score, min(1.0, abs(float(c["weight_e"])) * (0.4 + 0.6 * eps_pair)))

        limits: List[str] = []
        if not window.items:
            limits.append("Sem memórias confirmadas diretamente relevantes na janela de atenção A_t.")
        if hypotheses:
            limits.append(
                f"{len(hypotheses)} item(ns) em A_t são HIPÓTESES não confirmadas (separação epistêmica H3 ativa)."
            )
        if needs_review:
            limits.append(f"{len(needs_review)} neurônio(s) marcados para revisão (NEEDS_REVIEW).")
        if window.active_conflicts:
            limits.append(f"{len(window.active_conflicts)} aresta(s) inibitória(s)/contraditória(s) ativa(s).")

        return {
            "verified_count": len(facts_and_rules),
            "hypothesis_count": len(hypotheses),
            "needs_review_count": len(needs_review),
            "mean_confidence": round(float(mean_conf), 4),
            "conflict_score": round(float(conflict_score), 4),
            "limits": limits,
        }

    async def propagate_invalidation(
        self,
        store: L2SQLiteStore,
        l1_cache: L1Cache,
        root_neuron_id: str,
        params: CognitiveParams,
        invalidate_root: bool = True,
        new_confidence: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Contenção de contágio epistêmico estilo NELL (Seções 7.3 e 9.3)."""
        root = await store.get_neuron(root_neuron_id)
        if root is None:
            raise ValueError(f"Neurônio '{root_neuron_id}' não encontrado.")

        if invalidate_root:
            root.status = NeuronStatus.INVALIDATED
            root.confidence = 0.0
        elif new_confidence is not None:
            root.confidence = max(0.0, min(1.0, float(new_confidence)))
            if root.confidence < 0.35:
                root.status = NeuronStatus.NEEDS_REVIEW

        lineage_edges = await store.list_lineage()
        children_of: Dict[str, List[str]] = {}
        for edge in lineage_edges:
            children_of.setdefault(edge.parent_id, []).append(edge.child_id)

        updated_neurons: List[Neuron] = [root]
        affected_ids: List[str] = [root.id]
        visited: Set[str] = {root.id}
        queue = deque([(root.id, root.confidence)])

        while queue:
            parent_id, parent_conf = queue.popleft()
            for child_id in children_of.get(parent_id, []):
                if child_id in visited:
                    continue
                visited.add(child_id)
                child = await store.get_neuron(child_id)
                if child is None:
                    continue
                # Teto de proveniência: eps_b <= rho_prop * eps_a
                capped_conf = round(min(child.confidence, params.rho_prop * parent_conf), 6)
                child.confidence = capped_conf
                child.status = (
                    NeuronStatus.INVALIDATED
                    if (invalidate_root and capped_conf <= 0.05)
                    else NeuronStatus.NEEDS_REVIEW
                )
                updated_neurons.append(child)
                affected_ids.append(child.id)
                queue.append((child.id, child.confidence))

        await store.update_neurons_bulk(updated_neurons)
        invalidated_l1 = l1_cache.invalidate_by_neurons(affected_ids)
        return {
            "root_id": root.id,
            "affected_neuron_ids": affected_ids,
            "affected_count": len(affected_ids),
            "l1_entries_invalidated": invalidated_l1,
        }


class PreRequestEngine:
    """Loop de Chamada Prévia (Seção 3): calcula Omega(t), Fadiga F(t) e emite C_pre."""

    def __init__(self) -> None:
        self._fatigue: float = 0.0
        self._last_update_ts: float = time.time()
        self.total_calls_emitted: int = 0

    def current_fatigue(self, params: CognitiveParams, now_ts: Optional[float] = None) -> float:
        t_now = now_ts if now_ts is not None else time.time()
        dt_min = max(0.0, (t_now - self._last_update_ts) / 60.0)
        decayed = self._fatigue * math.exp(-params.delta_f * dt_min)
        return float(max(0.0, min(1.0, decayed)))

    def record_pre_call(self, params: CognitiveParams, now_ts: Optional[float] = None) -> float:
        t_now = now_ts if now_ts is not None else time.time()
        decayed = self.current_fatigue(params, t_now)
        self._fatigue = float(min(1.0, decayed + params.eta_f))
        self._last_update_ts = t_now
        self.total_calls_emitted += 1
        return self._fatigue

    def reset_fatigue(self) -> None:
        self._fatigue = 0.0
        self._last_update_ts = time.time()

    def evaluate(
        self,
        user_text: str,
        attention_window: AttentionWindow,
        subsym_features: Dict[str, Any],
        data_audit: Dict[str, Any],
        params: CognitiveParams,
        now_ts: Optional[float] = None,
        record_if_fired: bool = False,
    ) -> PreCallEvaluation:
        t_now = now_ts if now_ts is not None else time.time()
        fatigue = self.current_fatigue(params, t_now)

        risk = float(subsym_features.get("risk", 0.0))
        ambiguity = float(subsym_features.get("ambiguity", 0.0))
        conflict = float(data_audit.get("conflict_score", 0.0))

        # Oportunidade associativa proativa: memória relevante de alto peso encontrada em A_t
        top_sim = attention_window.items[0].semantic_sim if attention_window.items else 0.0
        top_weight = attention_window.items[0].neuron.weight if attention_window.items else 0.0
        opp_cue = float(subsym_features.get("opportunity_cue", 0.0))
        opportunity = float(
            max(
                opp_cue,
                0.82 * min(1.0, 0.55 * top_sim + 0.45 * top_weight) if (top_sim >= 0.52 and top_weight >= 0.55) else 0.0,
            )
        )

        # Conflito de alta confiança entre neurônios ativos também eleva risco operacional
        if conflict >= 0.55:
            risk = max(risk, min(1.0, 0.78 * conflict + 0.15))

        # Se risco crítico, reduz temporariamente o peso da fadiga para não silenciar alertas vitais
        critical_override = risk >= params.tau_risk_critical
        effective_omega_fatigue = (
            params.omega_fatigue * params.critical_fatigue_scale if critical_override else params.omega_fatigue
        )

        omega = (
            params.omega_risk * risk
            + params.omega_amb * ambiguity
            + params.omega_opp * opportunity
            + params.omega_conf * conflict
            - effective_omega_fatigue * fatigue
        )

        trigger_branch = (
            risk >= params.tau_risk
            or ambiguity >= params.tau_amb
            or opportunity >= params.tau_opp
        )
        should_call = (omega >= params.theta_call) and trigger_branch

        pre_call_msg: Optional[PreCallMessage] = None
        if should_call:
            pre_call_msg = self._format_pre_call(
                user_text=user_text,
                attention_window=attention_window,
                data_audit=data_audit,
                risk=risk,
                ambiguity=ambiguity,
                opportunity=opportunity,
                conflict=conflict,
            )
            if record_if_fired:
                fatigue = self.record_pre_call(params, t_now)

        return PreCallEvaluation(
            should_call=should_call,
            omega=round(float(omega), 4),
            threshold=params.theta_call,
            risk=round(float(risk), 4),
            ambiguity=round(float(ambiguity), 4),
            opportunity=round(float(opportunity), 4),
            conflict=round(float(conflict), 4),
            fatigue=round(float(fatigue), 4),
            critical_override=critical_override,
            pre_call=pre_call_msg,
        )

    def _format_pre_call(
        self,
        user_text: str,
        attention_window: AttentionWindow,
        data_audit: Dict[str, Any],
        risk: float,
        ambiguity: float,
        opportunity: float,
        conflict: float,
    ) -> PreCallMessage:
        ref_ids = [it.neuron.id for it in attention_window.items[:3]]

        if risk >= 0.65 or conflict >= 0.55:
            conflict_txt = ""
            if attention_window.active_conflicts:
                c0 = attention_window.active_conflicts[0]
                conflict_txt = f" Conflito ativo entre '{c0['source_preview']}' e '{c0['target_preview']}'."
            return PreCallMessage(
                call_type=PreCallType.RISK_ALERT,
                title="Alerta de Risco / Inconsistência (Visão + Data)",
                message=(
                    f"Antes de prosseguir: detectei risco elevado ({risk:.2f}) ou tensão epistêmica ({conflict:.2f})."
                    f"{conflict_txt} Confirma que deseja seguir ou prefere ajustar com segurança?"
                ),
                options=["Ajustar escopo com segurança", "Seguir assumindo o risco", "Cancelar ação"],
                referenced_neuron_ids=ref_ids,
            )

        if ambiguity >= 0.65:
            return PreCallMessage(
                call_type=PreCallType.INTENT_CALIBRATION,
                title="Calibração de Intenção / Escopo (Visão)",
                message=(
                    f"Sua solicitação ('{user_text[:70]}') apresenta ambiguidade ({ambiguity:.2f}). "
                    "Para evitar retrabalho, qual prioridade vale agora?"
                ),
                options=["Execução rápida (rascunho mínimo)", "Análise profunda com verificação Data", "Especificar alvo exato"],
                referenced_neuron_ids=ref_ids,
            )

        if data_audit.get("hypothesis_count", 0) > 0 or data_audit.get("mean_confidence", 1.0) < 0.55:
            return PreCallMessage(
                call_type=PreCallType.PREMISE_CHECK,
                title="Checagem de Premissa / Limite (Data)",
                message=(
                    f"A base relacionada tem confiança média {data_audit.get('mean_confidence', 0.0):.2f} "
                    "ou depende de hipóteses não confirmadas. Devo responder marcando premissas padrão ou você informa o valor exato?"
                ),
                options=["Assumir padrão com ressalva explícita", "Informar parâmetro exato agora"],
                referenced_neuron_ids=ref_ids,
            )

        top_mem = attention_window.items[0].neuron.content[:90] if attention_window.items else "padrão salvo"
        return PreCallMessage(
            call_type=PreCallType.ASSOCIATIVE_RESCUE,
            title="Resgate Associativo Proativo (Neurônio)",
            message=(
                f"Isso toca diretamente na memória consolidada: \"{top_mem}\" (oportunidade={opportunity:.2f}). "
                "Quer reaproveitar essa regra ou abrir exceção?"
            ),
            options=["Reaproveitar memória/regra", "Abrir exceção pontual"],
            referenced_neuron_ids=ref_ids,
        )
