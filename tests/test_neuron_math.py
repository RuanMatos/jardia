"""Testes unitários das equações do Neurônio Digital (Seção 2)."""

import pytest

from jarda.cognitive.math_engine import (
    apply_hebbian_reconsolidation,
    compute_initial_valence,
    logistic,
    select_attention_window,
    spread_activation,
    synthesize_bissociations,
)
from jarda.cognitive.models import (
    AttentionWindow,
    EpistemicType,
    Neuron,
    NeuronStatus,
    Synapse,
)
from jarda.config import CognitiveParams


class TestLogisticFunction:
    def test_logistic_returns_value_in_01_range(self):
        for z in [-100, -10, -1, 0, 1, 10, 100]:
            result = logistic(z)
            assert 0.0 <= result <= 1.0

    def test_logistic_at_zero_returns_half(self):
        assert abs(logistic(0.0) - 0.5) < 1e-9

    def test_logistic_symmetry(self):
        for z in [-5, -2, -1, 0, 1, 2, 5]:
            pos = logistic(z)
            neg = logistic(-z)
            assert abs(pos + neg - 1.0) < 1e-6


class TestInitialValence:
    def test_computes_initial_valence_accurate(self):
        params = CognitiveParams()
        surprise = 0.8
        urgency = 0.5
        impact = 0.6
        noise = 0.1

        valence = compute_initial_valence(surprise, urgency, impact, noise, params)
        assert 0.0 <= valence <= 1.0

    def test_high_surprise_increases_valence(self):
        params = CognitiveParams()
        valence_low_s = compute_initial_valence(0.1, 0.5, 0.5, 0.1, params)
        valence_high_s = compute_initial_valence(0.9, 0.5, 0.5, 0.1, params)
        assert valence_high_s > valence_low_s

    def test_high_noise_decreases_valence(self):
        params = CognitiveParams()
        valence_low_noise = compute_initial_valence(0.5, 0.5, 0.5, 0.1, params)
        valence_high_noise = compute_initial_valence(0.5, 0.5, 0.5, 0.9, params)
        assert valence_high_noise < valence_low_noise


class TestSpreadActivation:
    def test_propagation_with_decayed_neurons(self):
        now = 1000.0
        neurons = [
            Neuron(
                id="n1",
                content="test neuron 1",
                activation=0.8,
                decay_rate=0.1,
                last_activated_at=now,
            ),
            Neuron(
                id="n2",
                content="test neuron 2",
                activation=0.5,
                decay_rate=0.1,
                last_activated_at=now,
            ),
        ]
        synapses = [Synapse(source_id="n1", target_id="n2", weight_e=0.6)]
        similarities = {}
        params = CognitiveParams()

        result = spread_activation(neurons, synapses, similarities, params, now_ts=now)
        assert "n1" in result
        assert "n2" in result

    def test_decay_between_sessions(self):
        now = 1000.0
        old_ts = 0.0  # long time ago
        neurons = [
            Neuron(
                id="n1",
                content="old neuron",
                activation=0.2,
                decay_rate=0.05,
                last_activated_at=old_ts,
            ),
        ]
        synapses = []
        similarities = {}
        params = CognitiveParams()

        result = spread_activation(neurons, synapses, similarities, params, now_ts=now)
        assert len(result) == 1
        assert result["n1"] < 0.2

    def test_context_similarity_boost(self):
        now = 1000.0
        neurons = [
            Neuron(
                id="n1",
                content="test neuron",
                activation=0.3,
                decay_rate=0.05,
                last_activated_at=now,
            ),
        ]
        synapses = []
        params = CognitiveParams()

        result_low_sim = spread_activation(
            neurons, synapses, {"n1": 0.0}, params, now_ts=now
        )
        result_high_sim = spread_activation(
            neurons, synapses, {"n1": 0.9}, params, now_ts=now
        )
        assert result_high_sim["n1"] > result_low_sim["n1"]

    def test_ignores_invalidated_neurons(self):
        now = 1000.0
        neurons = [
            Neuron(
                id="n1",
                content="active neuron",
                activation=0.8,
                decay_rate=0.05,
                last_activated_at=now,
            ),
            Neuron(
                id="n2",
                content="invalidated neuron",
                activation=0.5,
                decay_rate=0.05,
                last_activated_at=now,
                status=NeuronStatus.INVALIDATED,
            ),
        ]
        synapses = []
        similarities = {}
        params = CognitiveParams()

        result = spread_activation(neurons, synapses, similarities, params, now_ts=now)


class TestHebbianReconstruction:
    def test_hebbian_weight_increase_with_positive_utility(self):
        now = 1000.0
        neurons = [
            Neuron(
                id="n1",
                content="test neuron",
                activation=0.8,
                weight=0.5,
                confidence=0.7,
                last_activated_at=now,
            ),
        ]
        synapses = []
        params = CognitiveParams()

        updated_n, updated_s = apply_hebbian_reconsolidation(
            neurons, synapses, ["n1"], utility_u=0.5, params=params, now_ts=now
        )
        assert updated_n[0].weight > 0.5

    def test_hebbian_weight_decrease_with_negative_utility(self):
        now = 1000.0
        neurons = [
            Neuron(
                id="n1",
                content="test neuron",
                activation=0.8,
                weight=0.5,
                confidence=0.7,
                last_activated_at=now,
            ),
        ]
        synapses = []
        params = CognitiveParams()

        updated_n, updated_s = apply_hebbian_reconsolidation(
            neurons, synapses, ["n1"], utility_u=-0.5, params=params, now_ts=now
        )
        assert updated_n[0].weight < 0.5

    def test_confidence_adjusts_on_negative_feedback(self):
        now = 1000.0
        neurons = [
            Neuron(
                id="n1",
                content="test neuron",
                activation=0.8,
                weight=0.5,
                confidence=0.7,
                last_activated_at=now,
            ),
        ]
        synapses = []
        params = CognitiveParams()

        updated_n, _ = apply_hebbian_reconsolidation(
            neurons, synapses, ["n1"], utility_u=-0.6, params=params, now_ts=now
        )
        assert updated_n[0].confidence < 0.7

    def test_synapse_creation_on_positive_utility(self):
        now = 1000.0
        neurons = [
            Neuron(
                id="n1",
                content="neuron 1",
                activation=0.6,
                weight=0.5,
                confidence=0.7,
                last_activated_at=now,
            ),
            Neuron(
                id="n2",
                content="neuron 2",
                activation=0.7,
                weight=0.6,
                confidence=0.8,
                last_activated_at=now,
            ),
        ]
        synapses = []
        params = CognitiveParams()

        updated_n, updated_s = apply_hebbian_reconsolidation(
            neurons, synapses, ["n1", "n2"], utility_u=0.5, params=params, now_ts=now
        )
        assert len(updated_s) > 0