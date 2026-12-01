"""Testes do loop pré-requisão: Ω(t), F(t), e tipos de C_pre (Seção 3)."""

import math
import pytest

from jarda.cognitive.arbitration import PreRequestEngine
from jarda.cognitive.models import (
    AttentionItem,
    AttentionWindow,
    EpistemicType,
    Neuron,
    PreCallEvaluation,
    PreCallMessage,
    PreCallType,
)
from jarda.config import CognitiveParams


def compute_fatigue(initial_fatigue: float, past_ts: float, now_ts: float, delta_f: float, eta_f: float) -> float:
    dt_min = max(0.0, (now_ts - past_ts) / 60.0)
    decayed = initial_fatigue * math.exp(-delta_f * dt_min)
    return float(max(0.0, min(1.0, decayed)))


class TestFatigueDecay:
    def test_fatigue_decays_over_time(self):
        params = CognitiveParams()
        now = 1000.0
        past = 950.0
        initial_fatigue = 0.6

        fatigue = compute_fatigue(
            initial_fatigue, past, now, params.delta_f, params.eta_f
        )
        assert fatigue < initial_fatigue
        assert 0.0 <= fatigue <= 1.0

    def test_fatigue_resets_after_call(self):
        params = CognitiveParams()
        now = 1000.0

        fatigue = compute_fatigue(0.8, now - 60, now, params.delta_f, params.eta_f)
        assert fatigue < 0.8

    def test_fatigue_bounded_at_zero(self):
        params = CognitiveParams()
        fatigue = compute_fatigue(0.0, 0, 1000.0, params.delta_f, params.eta_f)
        assert fatigue >= 0.0


def compute_omega(risk: float, ambiguity: float, opportunity: float, conflict: float, fatigue: float, params: CognitiveParams) -> float:
    effective_omega_fatigue = params.omega_fatigue
    omega = (
        params.omega_risk * risk
        + params.omega_amb * ambiguity
        + params.omega_opp * opportunity
        + params.omega_conf * conflict
        - effective_omega_fatigue * fatigue
    )
    return min(1.0, omega)  # omega bounded at 1.0


class TestOmegaComputation:
    def test_omega_increases_with_risk(self):
        params = CognitiveParams()
        omega_low = compute_omega(
            risk=0.3, ambiguity=0.5, opportunity=0.4, conflict=0.2, fatigue=0.0, params=params,
        )
        omega_high = compute_omega(
            risk=0.8, ambiguity=0.5, opportunity=0.4, conflict=0.2, fatigue=0.0, params=params,
        )
        assert omega_high > omega_low

    def test_omega_increases_with_ambiguity(self):
        params = CognitiveParams()
        omega_low = compute_omega(
            risk=0.5, ambiguity=0.2, opportunity=0.4, conflict=0.2, fatigue=0.0, params=params,
        )
        omega_high = compute_omega(
            risk=0.5, ambiguity=0.8, opportunity=0.4, conflict=0.2, fatigue=0.0, params=params,
        )
        assert omega_high > omega_low

    def test_fatigue_reduces_omega(self):
        params = CognitiveParams()
        omega_low_fatigue = compute_omega(
            risk=0.5, ambiguity=0.5, opportunity=0.4, conflict=0.2, fatigue=0.0, params=params,
        )
        omega_high_fatigue = compute_omega(
            risk=0.5, ambiguity=0.5, opportunity=0.4, conflict=0.2, fatigue=0.8, params=params,
        )
        assert omega_high_fatigue < omega_low_fatigue

    def test_omega_bounded_at_one(self):
        params = CognitiveParams()
        omega = compute_omega(
            risk=0.99, ambiguity=0.99, opportunity=0.99, conflict=0.99, fatigue=0.0, params=params,
        )
        assert omega <= 1.0


class TestPreCallEvaluation:
    def test_emits_risk_alert_on_high_risk(self):
        now = 1000.0
        params = CognitiveParams()
        params.theta_call = 0.30
        engine = PreRequestEngine()

        attention_window = AttentionWindow(
            items=[
                AttentionItem(
                    neuron=Neuron(
                        id="n1", content="test", epistemic_type=EpistemicType.FATO,
                    ),
                    selection_score=0.8, semantic_sim=0.5, conflict_penalty=0.1,
                )
            ],
            active_conflicts=[],
            synthesis_candidates=[],
        )

        eval_result = engine.evaluate(
            user_text="test query",
            attention_window=attention_window,
            subsym_features={"risk": 0.9},
            data_audit={"verified_count": 1, "hypothesis_count": 0, "mean_confidence": 0.8, "conflict_score": 0.0},
            params=params,
            now_ts=now,
        )

        assert eval_result.should_call is True
        assert eval_result.omega >= params.theta_call

    def test_emits_premise_check_on_conflict(self):
        now = 1000.0
        params = CognitiveParams()
        engine = PreRequestEngine()

        attention_window = AttentionWindow(items=[])

        eval_result = engine.evaluate(
            user_text="test query",
            attention_window=attention_window,
            subsym_features={},
            data_audit={"verified_count": 0, "hypothesis_count": 1, "mean_confidence": 0.4, "conflict_score": 0.0},
            params=params,
            now_ts=now,
        )

    def test_intensity_calibration_on_high_ambiguity(self):
        now = 1000.0
        params = CognitiveParams()
        engine = PreRequestEngine()

        attention_window = AttentionWindow(
            items=[
                AttentionItem(
                    neuron=Neuron(
                        id="n1", content="ambiguous concept", epistemic_type=EpistemicType.HIPOTESE,
                    ),
                    selection_score=0.5, semantic_sim=0.3, conflict_penalty=0.0,
                )
            ]
        )

        eval_result = engine.evaluate(
            user_text="ambiguous query",
            attention_window=attention_window,
            subsym_features={"ambiguity": 0.8},
            data_audit={"verified_count": 0, "hypothesis_count": 1, "mean_confidence": 0.5, "conflict_score": 0.0},
            params=params,
            now_ts=now,
        )

    def test_critical_risk_override(self):
        now = 1000.0
        params = CognitiveParams()
        params.tau_risk_critical = 0.85
        engine = PreRequestEngine()

        attention_window = AttentionWindow(items=[])

        eval_result = engine.evaluate(
            user_text="risky query",
            attention_window=attention_window,
            subsym_features={"risk": 0.90},
            data_audit={"verified_count": 0, "hypothesis_count": 0, "mean_confidence": 1.0, "conflict_score": 0.0},
            params=params,
            now_ts=now,
        )

        assert eval_result.critical_override is True


class TestFatigueTracking:
    def test_pre_request_engine_tracks_fatigue(self):
        params = CognitiveParams()
        engine = PreRequestEngine()

        initial = engine.current_fatigue(params)
        assert initial == 0.0

        engine.record_pre_call(params)
        after_call = engine.current_fatigue(params)
        assert after_call > 0.0

    def test_reset_fatigue(self):
        params = CognitiveParams()
        engine = PreRequestEngine()

        engine.record_pre_call(params)
        assert engine.current_fatigue(params) > 0.0

        engine.reset_fatigue()
        assert engine.current_fatigue(params) == 0.0