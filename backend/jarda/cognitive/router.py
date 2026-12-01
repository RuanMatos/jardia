"""Roteador Cognitivo Híbrido Local-First vs API Externa + Sanitização Data (Seção 9.1)."""

from __future__ import annotations

import re
from typing import List, Tuple

from jarda.cognitive.models import (
    AgentRole,
    AttentionWindow,
    NetworkMode,
    PreCallEvaluation,
    RoutingDecision,
)
from jarda.config import CognitiveParams


class HybridRouter:
    """Avalia C(t) = b1*Depth + b2*MultiHop + b3*(1 - eps_local) + b4*Risk e protege dados antes de APIs."""

    COMPLEX_TERMS = (
        "arquitetura",
        "refatorar",
        "multi-arquivo",
        "multiplos arquivos",
        "múltiplos arquivos",
        "debug",
        "depurar",
        "benchmark",
        "prova formal",
        "otimizar",
        "migração",
        "migracao",
        "planejamento completo",
        "sistema completo",
    )

    SECRET_PATTERNS = [
        (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_GEMINI_KEY]"),
        (re.compile(r"sk-[0-9A-Za-z\-_]{16,}"), "[REDACTED_API_KEY]"),
        (re.compile(r"(?i)(bearer\s+)[0-9A-Za-z\._\-]{16,}"), r"\1[REDACTED_TOKEN]"),
        (re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+"), r"C:\\Users\\[USER]"),
        (re.compile(r"/home/[^/\s]+"), "/home/[USER]"),
    ]

    def evaluate_routing(
        self,
        user_text: str,
        role_mode: AgentRole,
        attention_window: AttentionWindow,
        pre_eval: PreCallEvaluation,
        network_mode: NetworkMode,
        gemini_available: bool,
        params: CognitiveParams,
    ) -> RoutingDecision:
        low = user_text.lower()
        words = len(low.split())
        complex_hits = sum(1 for term in self.COMPLEX_TERMS if term in low)

        depth = min(
            1.0,
            0.18
            + 0.18 * complex_hits
            + min(0.35, words / 90.0)
            + (0.20 if role_mode in (AgentRole.PROGRAMMER, AgentRole.AUTONOMOUS) else 0.0),
        )

        # Saltos inferenciais: presença de múltiplos nós distintos + candidatos de bissociação ou conflitos
        n_items = len(attention_window.items)
        distinct_types = len({it.neuron.epistemic_type for it in attention_window.items})
        multihop = min(
            1.0,
            0.10
            + (0.12 * min(4, n_items))
            + (0.12 * max(0, distinct_types - 1))
            + (0.18 if attention_window.active_conflicts else 0.0),
        )

        if attention_window.items:
            mean_eps = sum(it.neuron.confidence for it in attention_window.items) / len(attention_window.items)
        else:
            mean_eps = 0.45
        local_uncertainty = max(0.0, min(1.0, 1.0 - mean_eps))
        risk = pre_eval.risk

        complexity_c = (
            params.beta_depth * depth
            + params.beta_multihop * multihop
            + params.beta_uncertainty * local_uncertainty
            + params.beta_risk * risk
        )

        wants_api = complexity_c >= params.theta_api
        if wants_api and network_mode != NetworkMode.OFFLINE_STRICT and gemini_available:
            preview, _ = self.sanitize_context_for_api(user_text, attention_window)
            target = "gemini_api"
            reason = (
                f"C(t)={complexity_c:.2f} >= Θ_api={params.theta_api:.2f}; "
                "escalado para Gemini API após sanitização Data."
            )
        elif wants_api and network_mode == NetworkMode.OFFLINE_STRICT:
            preview = None
            target = "ollama_local"
            reason = (
                f"C(t)={complexity_c:.2f} >= Θ_api, mas modo OFFLINE_STRICT bloqueia tráfego externo; "
                "mantido no modelo local."
            )
        elif wants_api and not gemini_available:
            preview = None
            target = "ollama_local"
            reason = (
                f"C(t)={complexity_c:.2f} >= Θ_api, porém GEMINI_API_KEY não configurada; "
                "executado localmente."
            )
        else:
            preview = None
            target = "ollama_local"
            reason = f"C(t)={complexity_c:.2f} < Θ_api={params.theta_api:.2f}; resolvido Local-First."

        return RoutingDecision(
            complexity_c=round(float(complexity_c), 4),
            threshold_api=params.theta_api,
            target=target,
            depth=round(float(depth), 4),
            multihop=round(float(multihop), 4),
            local_uncertainty=round(float(local_uncertainty), 4),
            risk=round(float(risk), 4),
            sanitized_payload_preview=preview,
            reason=reason,
        )

    def sanitize_context_for_api(
        self,
        user_text: str,
        attention_window: AttentionWindow,
    ) -> Tuple[str, List[str]]:
        """Data Context Minimizer: remove PII/caminhos/chaves e envia apenas o recorte mínimo de A_t."""
        sanitized_prompt = self._redact(user_text)
        sanitized_memories: List[str] = []
        for it in attention_window.items[:5]:
            n = it.neuron
            clean_mem = self._redact(n.content)
            sanitized_memories.append(f"[{n.epistemic_type.value} | eps={n.confidence:.2f}] {clean_mem}")

        payload_preview = (
            f"Prompt sanitizado: {sanitized_prompt}\n"
            f"Contexto mínimo A_t ({len(sanitized_memories)} nós):\n"
            + ("\n".join(sanitized_memories) if sanitized_memories else "(vazio)")
        )
        return payload_preview, sanitized_memories

    def _redact(self, text: str) -> str:
        out = text
        for pattern, repl in self.SECRET_PATTERNS:
            out = pattern.sub(repl, out)
        return out
