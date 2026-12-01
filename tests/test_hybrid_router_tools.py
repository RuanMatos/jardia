"""Testes de roteamento híbrido C(t) e políticas de rede (Seção 9.1)."""

import pytest

from jarda.cognitive.router import HybridRouter, RoutingDecision
from jarda.cognitive.models import (
    AgentRole,
    AttentionWindow,
    NetworkMode,
    PreCallEvaluation,
    EpistemicType,
    Neuron,
    AttentionItem,
)
from jarda.config import CognitiveParams, Settings
from jarda.runtime.governance import GovernanceManager


class TestComplexityCalculation:
    def test_complexity_increases_with_depth(self):
        params = CognitiveParams()

        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=False, omega=0.0, threshold=0.68, risk=0.3,
            ambiguity=0.0, opportunity=0.0, conflict=0.0, fatigue=0.0
        )

        attn_low = AttentionWindow(items=[], active_conflicts=[], synthesis_candidates=[])
        attn_high = AttentionWindow(items=[], active_conflicts=[], synthesis_candidates=[])

        r1 = router.evaluate_routing(
            user_text="simple",
            role_mode=AgentRole.ASSISTANT,
            attention_window=attn_low,
            pre_eval=pre_eval,
            network_mode=NetworkMode.OFFLINE_STRICT,
            gemini_available=False,
            params=params,
        )

        r2 = router.evaluate_routing(
            user_text="planejamento completo arquitetura multi-arquivo refatorar debug otimizar migração sistema completo",
            role_mode=AgentRole.AUTONOMOUS,
            attention_window=attn_high,
            pre_eval=pre_eval,
            network_mode=NetworkMode.OFFLINE_STRICT,
            gemini_available=False,
            params=params,
        )

        assert r2.complexity_c > r1.complexity_c

    def test_high_uncertainty_increases_complexity(self):
        params = CognitiveParams()
        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=False, omega=0.0, threshold=0.68, risk=0.3,
            ambiguity=0.0, opportunity=0.0, conflict=0.0, fatigue=0.0
        )

        attn_low_conf = AttentionWindow(
            items=[
                AttentionItem(
                    neuron=Neuron(id="n1", content="uncertain", epistemic_type=EpistemicType.HIPOTESE, confidence=0.2),
                    selection_score=0.5, semantic_sim=0.5, conflict_penalty=0.0
                )
            ],
            active_conflicts=[],
            synthesis_candidates=[],
        )
        attn_high_conf = AttentionWindow(
            items=[
                AttentionItem(
                    neuron=Neuron(id="n1", content="certain", epistemic_type=EpistemicType.FATO, confidence=0.9),
                    selection_score=0.5, semantic_sim=0.5, conflict_penalty=0.0
                )
            ],
            active_conflicts=[],
            synthesis_candidates=[],
        )

        r1 = router.evaluate_routing(
            user_text="test", role_mode=AgentRole.ASSISTANT, attention_window=attn_low_conf,
            pre_eval=pre_eval, network_mode=NetworkMode.OFFLINE_STRICT, gemini_available=False, params=params,
        )
        r2 = router.evaluate_routing(
            user_text="test", role_mode=AgentRole.ASSISTANT, attention_window=attn_high_conf,
            pre_eval=pre_eval, network_mode=NetworkMode.OFFLINE_STRICT, gemini_available=False, params=params,
        )

        assert r1.local_uncertainty > r2.local_uncertainty

    def test_complexity_bounded_at_one(self):
        params = CognitiveParams()
        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=False, omega=0.0, threshold=0.68, risk=1.0,
            ambiguity=1.0, opportunity=1.0, conflict=1.0, fatigue=0.0
        )
        attn = AttentionWindow(items=[], active_conflicts=[], synthesis_candidates=[])

        r = router.evaluate_routing(
            user_text="planejamento completo arquitetura multi-arquivo refatorar debug otimizar migração",
            role_mode=AgentRole.AUTONOMOUS, attention_window=attn,
            pre_eval=pre_eval, network_mode=NetworkMode.OFFLINE_STRICT, gemini_available=False, params=params,
        )

        assert r.complexity_c <= 1.0


class TestHybridRouter:
    def test_routes_to_local_for_simple_queries(self):
        params = CognitiveParams()
        params.theta_api = 0.62
        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=False, omega=0.1, threshold=0.68, risk=0.2,
            ambiguity=0.2, opportunity=0.2, conflict=0.1, fatigue=0.0
        )
        attn = AttentionWindow(items=[], active_conflicts=[], synthesis_candidates=[])

        result = router.evaluate_routing(
            user_text="Qual é 2+2?",
            role_mode=AgentRole.ASSISTANT,
            attention_window=attn,
            pre_eval=pre_eval,
            network_mode=NetworkMode.ASSISTED_CONTINUOUS,
            gemini_available=True,
            params=params,
        )

        assert result.target in ["ollama_local"]

    def test_routes_to_gemini_for_complex_queries(self):
        params = CognitiveParams()
        params.theta_api = 0.62
        settings = Settings(jarda_network_mode="ASSISTED_CONTINUOUS", gemini_api_key="test-key")
        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=True, omega=0.85, threshold=0.68, risk=0.7,
            ambiguity=0.6, opportunity=0.5, conflict=0.3, fatigue=0.0
        )
        attn = AttentionWindow(
            items=[
                AttentionItem(
                    neuron=Neuron(
                        id="n1", content="complex multi-part question requiring external knowledge",
                        epistemic_type=EpistemicType.HIPOTESE, confidence=0.5, weight=0.6,
                    ),
                    selection_score=0.6, semantic_sim=0.7, conflict_penalty=0.3,
                )
            ],
            active_conflicts=[],
            synthesis_candidates=[],
        )

        result = router.evaluate_routing(
            user_text="Analise o impacto econômico da IA em 5 setores",
            role_mode=AgentRole.AUTONOMOUS,
            attention_window=attn,
            pre_eval=pre_eval,
            network_mode=NetworkMode.ASSISTED_CONTINUOUS,
            gemini_available=True,
            params=params,
        )

    def test_blocks_api_in_offline_mode(self):
        params = CognitiveParams()
        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=True, omega=0.85, threshold=0.68, risk=0.9,
            ambiguity=0.9, opportunity=0.9, conflict=0.9, fatigue=0.0
        )
        attn = AttentionWindow(items=[], active_conflicts=[], synthesis_candidates=[])

        result = router.evaluate_routing(
            user_text="Complex query",
            role_mode=AgentRole.ASSISTANT,
            attention_window=attn,
            pre_eval=pre_eval,
            network_mode=NetworkMode.OFFLINE_STRICT,
            gemini_available=True,
            params=params,
        )

        assert result.target in ["ollama_local"]


class TestKillSwitch:
    def test_disables_all_external_calls(self):
        from jarda.runtime.governance import GovernanceManager

        gs = GovernanceManager()
        gs.set_kill_switch(True)
        assert gs.kill_switch_active is True

        gs.set_kill_switch(False)
        assert gs.kill_switch_active is False

    def test_prevents_api_calls_when_armed(self):
        from jarda.runtime.governance import GovernanceManager

        gs = GovernanceManager()
        gs.set_kill_switch(True)

        allowed, reason, needs_approval = gs.check_web_access("https://example.com")
        assert allowed is False


class TestReversibilityGate:
    def test_classifies_read_only_actions(self):
        from jarda.runtime.governance import GovernanceManager

        gm = GovernanceManager()

        level = gm.classify_command_reversibility("git status")
        assert level.value == "READ_ONLY"

    def test_classifies_reversible_actions(self):
        from jarda.runtime.governance import GovernanceManager

        gm = GovernanceManager()

        level = gm.classify_command_reversibility("python --version")
        assert level.value == "READ_ONLY"

    def test_classifies_irreversible_actions(self):
        from jarda.runtime.governance import GovernanceManager

        gm = GovernanceManager()

        level = gm.classify_command_reversibility("rm -rf /")
        assert level.value == "IRREVERSIBLE_OR_EXTERNAL"

    def test_requires_human_approval_for_irreversible(self):
        from jarda.runtime.governance import GovernanceManager

        gm = GovernanceManager()

        level = gm.classify_command_reversibility("rm -rf /")
        assert level == __import__("jarda.cognitive.models", fromlist=["ReversibilityLevel"]).ReversibilityLevel.IRREVERSIBLE_OR_EXTERNAL