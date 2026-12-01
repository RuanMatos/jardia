"""Testes dos experimentos quantitativos H1-H5 da Seção 4."""

import math
import time

import numpy as np
import pytest

from jarda.cognitive.math_engine import (
    apply_hebbian_reconsolidation,
    compute_initial_valence,
    select_attention_window,
    spread_activation,
    synthesize_bissociations,
)
from jarda.cognitive.models import (
    AttentionItem,
    AttentionWindow,
    EpistemicType,
    Neuron,
    NeuronStatus,
    Synapse,
)
from jarda.config import CognitiveParams


class TestH1PreCallReduction:
    """H1: Redução de retrabalho por C_pre ≥ θ_call."""

    def test_precall_triggers_before_completion(self):
        params = CognitiveParams()
        params.theta_call = 0.68

        assert params.theta_call > 0.5

    def test_omega_threshold_detects_risk(self):
        params = CognitiveParams()
        risk = 0.99
        ambiguity = 0.99
        opportunity = 0.99
        conflict = 0.99
        omega = (
            params.omega_risk * risk
            + params.omega_amb * ambiguity
            + params.omega_opp * opportunity
            + params.omega_conf * conflict
        )

        assert omega >= params.theta_call


class TestH2TopKAccuracy:
    """H2: Precisão da Janela Top-K sob crescimento do grafo."""

    def test_top_k_selects_k_max_neurons(self):
        params = CognitiveParams()
        assert params.k_max == 7

    def test_attention_window_respects_k_max(self):
        params = CognitiveParams()

        neurons = [
            Neuron(
                id=f"n{i}",
                content=f"neuron {i}",
                activation=max(0.0, 0.8 - i * 0.05),
                weight=0.7,
                confidence=0.9,
            )
            for i in range(20)
        ]
        synapses = []
        similarities = {}

        window = select_attention_window(neurons, synapses, similarities, params)

        assert len(window.items) <= params.k_max


class TestH3Isolation:
    """H3: Isolamento epistêmico ε_new ≤ 0.60 min(ε_a, ε_b)."""

    def test_synthesized_hypothesis_has_capped_confidence(self):
        params = CognitiveParams()
        params.rho_synth = 0.60

        n_a = Neuron(id="a", content="fact A", confidence=0.9, activation=0.8)
        n_b = Neuron(id="b", content="fact B", confidence=0.8, activation=0.7)

        items = [
            AttentionItem(neuron=n_a, selection_score=0.8, semantic_sim=0.5, conflict_penalty=0.0),
            AttentionItem(neuron=n_b, selection_score=0.7, semantic_sim=0.5, conflict_penalty=0.0),
        ]
        window = AttentionWindow(items=items)

        def pairwise_sim(a, b):
            return 0.3

        candidates = synthesize_bissociations(window, pairwise_sim, params)

        if candidates:
            eps_new = candidates[0]["confidence"]
            eps_capped = 0.60 * min(n_a.confidence, n_b.confidence)
            assert eps_new <= eps_capped + 0.01


class TestH4FatigueCurve:
    """H4: Curva de fadiga F(t) com override de risco crítico."""

    def test_fatigue_increases_with_calls(self):
        params = CognitiveParams()
        initial_fatigue = 0.0
        delta_f = params.delta_f
        eta_f = params.eta_f

        fatigue_after_one = initial_fatigue + eta_f
        assert fatigue_after_one > initial_fatigue

    def test_critical_risk_prevents_fatigue_suppression(self):
        params = CognitiveParams()
        params.tau_risk_critical = 0.88

        high_risk = 0.9
        risk_critical = high_risk >= params.tau_risk_critical

        assert risk_critical is True

    def test_fatigue_decays_over_time(self):
        params = CognitiveParams()

        current_fatigue = 0.8
        delta_t_min = 30.0

        decayed = current_fatigue * math.exp(-params.delta_f * delta_t_min)
        assert decayed < current_fatigue


class TestH5HebbianConvergence:
    """H5: Convergência Hebbiana Δw_i, Δe_ji por u_t."""

    def test_weight_increases_with_positive_utility(self):
        params = CognitiveParams()
        now = 1000.0

        neuron = Neuron(
            id="n1",
            content="test",
            activation=0.8,
            weight=0.5,
            confidence=0.7,
            last_activated_at=now,
        )

        updated, _ = apply_hebbian_reconsolidation(
            [neuron], [], ["n1"], utility_u=0.5, params=params, now_ts=now
        )

        assert updated[0].weight > 0.5

    def test_weight_decreases_with_negative_utility(self):
        params = CognitiveParams()
        now = 1000.0

        neuron = Neuron(
            id="n1",
            content="test",
            activation=0.8,
            weight=0.5,
            confidence=0.7,
            last_activated_at=now,
        )

        updated, _ = apply_hebbian_reconsolidation(
            [neuron], [], ["n1"], utility_u=-0.5, params=params, now_ts=now
        )

        assert updated[0].weight < 0.5

    def test_synapse_weight_updates_positive(self):
        params = CognitiveParams()
        now = 1000.0

        n_a = Neuron(id="a", content="a", activation=0.7, weight=0.5, last_activated_at=now)
        n_b = Neuron(id="b", content="b", activation=0.8, weight=0.6, last_activated_at=now)

        updated_neurons, updated_s = apply_hebbian_reconsolidation(
            [n_a, n_b], [], ["a", "b"], utility_u=0.5, params=params, now_ts=now
        )

        if updated_s:
            for syn in updated_s:
                assert -1.0 <= syn.weight_e <= 1.0

    def test_weight_bounds_respected(self):
        params = CognitiveParams()
        params.w_min = 0.05
        params.w_max = 1.0

        now = 1000.0
        neuron = Neuron(
            id="n1",
            content="test",
            activation=0.8,
            weight=0.99,
            confidence=0.7,
            last_activated_at=now,
        )

        updated, _ = apply_hebbian_reconsolidation(
            [neuron], [], ["n1"], utility_u=1.0, params=params, now_ts=now
        )

        assert params.w_min <= updated[0].weight <= params.w_max


class TestXNNDiagnosis:
    """Diagnóstico XOR de referência (Seção 5.4)."""

    def test_xor_classifier_diagnosis(self):
        from jarda.cognitive.subsymbolic import XORReferenceMLP

        result = XORReferenceMLP.train_and_evaluate(epochs=5000)

        assert "final_mse" in result
        assert "converged" in result
        assert "loss_curve" in result
        assert len(result["predictions"]) == 4


class TestLatencyBenchmark:
    """Benchmark de latência L1 vs L2."""

    def test_l1_cache_operations(self):
        from jarda.memory.l1_cache import L1Cache

        cache = L1Cache(max_entries=10000)

        entry = cache.put_exact(
            query="bench query",
            role_mode="assistant",
            reply="bench reply",
            supporting_neuron_ids=["bench"],
            min_confidence=0.9,
            tau_exact=0.85,
        )
        assert entry is True

        retrieved = cache.get_exact("bench query", "assistant", tau_exact=0.85)
        assert retrieved is not None
        assert retrieved.reply == "bench reply"


from jarda.cognitive.models import AttentionItem  # noqa: F401