"""Testes de personalidade, alostase e filtros de valência construtiva (Seção 11)."""

import pytest

from jarda.cognitive.models import AttentionWindow
from jarda.cognitive.personality import PersonalityEngine, AllostaticState, CognitiveReappraisal
from jarda.config import CognitiveParams


class TestAllostasis:
    def test_regulate_turn_with_hostility(self):
        params = CognitiveParams()
        engine = PersonalityEngine()

        state, reappraisal = engine.regulate_turn(
            user_text="hello",
            hostility_in=0.0,
            data_audit={},
            attention_window=AttentionWindow(items=[]),
            params=params,
        )

        assert state.calm >= 0.0
        assert state.engagement >= 0.0
        assert state.rigor >= 0.0

    def test_calm_decreases_on_hostility(self):
        params = CognitiveParams()
        engine = PersonalityEngine()

        state1, _ = engine.regulate_turn("hello", 0.0, {}, AttentionWindow(items=[]), params)
        state2, _ = engine.regulate_turn("hello", 0.8, {}, AttentionWindow(items=[]), params)

        assert state2.calm < state1.calm

    def test_rigor_increases_on_hostility(self):
        params = CognitiveParams()
        engine = PersonalityEngine()

        state1, _ = engine.regulate_turn("hello", 0.0, {}, AttentionWindow(items=[]), params)
        state2, _ = engine.regulate_turn("hello", 0.8, {}, AttentionWindow(items=[]), params)

        assert state2.rigor > state1.rigor

    def test_t_gen_decreases_on_hostility(self):
        params = CognitiveParams()
        engine = PersonalityEngine()

        state1, _ = engine.regulate_turn("hello", 0.0, {}, AttentionWindow(items=[]), params)
        state2, _ = engine.regulate_turn("hello", 0.8, {}, AttentionWindow(items=[]), params)

        assert state2.t_gen < state1.t_gen


class TestPersonalityProfile:
    def test_big_five_initialization(self):
        params = CognitiveParams()

        assert 0.0 <= params.big_five.openness <= 1.0
        assert 0.0 <= params.big_five.conscientiousness <= 1.0
        assert 0.0 <= params.big_five.extraversion <= 1.0
        assert 0.0 <= params.big_five.agreeableness <= 1.0
        assert 0.0 <= params.big_five.neuroticism <= 1.0

    def test_personality_traits_remain_bounded(self):
        params = CognitiveParams()

        assert all(0.0 <= v <= 1.0 for v in [
            params.big_five.openness,
            params.big_five.conscientiousness,
            params.big_five.extraversion,
            params.big_five.agreeableness,
            params.big_five.neuroticism,
        ])


class TestCognitiveReappraisal:
    def test_reappraisal_structure(self):
        reappraisal = CognitiveReappraisal(
            raw_hostility=0.5,
            functional_intent="answer_question",
            deescalation_strategy="neutral_frame",
            anti_sycophancy_triggered=False,
            data_epistemic_limits=[],
        )

        assert reappraisal.raw_hostility == 0.5
        assert reappraisal.functional_intent == "answer_question"

    def test_anti_sycophancy_detector(self):
        from jarda.cognitive.personality import PersonalityEngine
        from jarda.cognitive.models import AttentionWindow, Neuron, EpistemicType, AttentionItem

        engine = PersonalityEngine()

        attention_window = AttentionWindow(
            items=[
                AttentionItem(
                    neuron=Neuron(
                        id="n1", content="test fact", epistemic_type=EpistemicType.FATO, confidence=0.9,
                    ),
                    selection_score=0.8, semantic_sim=0.5, conflict_penalty=0.0,
                )
            ],
            active_conflicts=[],
            synthesis_candidates=[],
        )

        # Testa com pressão assertiva e fato verificado
        is_sycophantic = engine._detect_anti_sycophancy("tenho certeza que concordo", attention_window)
        assert is_sycophantic is True


class TestConstructiveValenceFilter:
    def test_filters_emotional_markers(self):
        from jarda.cognitive.personality import PersonalityEngine
        from jarda.cognitive.models import EpisodicEvent

        engine = PersonalityEngine()

        event = EpisodicEvent(
            content="Temperature: 25°C", role="user", hostility_score=0.2
        )
        keep, sanitized = engine.filter_for_constructive_consolidation(event)

        assert keep is True
        assert "25" in sanitized

    def test_rejects_high_hostility_short_content(self):
        from jarda.cognitive.personality import PersonalityEngine
        from jarda.cognitive.models import EpisodicEvent

        engine = PersonalityEngine()

        event = EpisodicEvent(
            content="idiota!", role="user", hostility_score=0.9
        )
        keep, sanitized = engine.filter_for_constructive_consolidation(event)

        assert keep is False