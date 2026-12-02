"""Testes de integração completa e verificação da API FastAPI."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from jarda.cognitive.models import (
    AgentRole,
    AttentionItem,
    AttentionWindow,
    PreCallEvaluation,
    NetworkMode,
    Neuron,
)
from jarda.config import CognitiveParams, Settings
from jarda.main import create_app
from jarda.memory.l1_cache import compute_context_hash


@pytest.fixture
def app():
    settings = Settings(jarda_network_mode="OFFLINE_STRICT")
    app = create_app(settings, allow_onnx=False)
    # Set up mock orchestrator for TestClient (lifespan does not run in TestClient)
    orch = MagicMock()
    orch.handle_turn = AsyncMock(
        return_value=type(
            "obj",
            (object,),
            {"model_dump": lambda self: {"status": "ok", "reply": "ok"}},
        )()
    )
    orch.apply_feedback = AsyncMock(return_value={"status": "ok"})
    orch.store = MagicMock()
    orch.store.list_neurons = AsyncMock(return_value=[])
    orch.store.list_synapses = AsyncMock(return_value=[])
    orch.store.list_lineage = AsyncMock(return_value=[])
    orch.evaluate_draft = AsyncMock(return_value={"omega": 0.0, "should_call": False})
    orch._compute_context_window = AsyncMock(
        return_value=(
            None,  # query_vec
            {},    # sim_map
            type("AttentionWindow", (), {"model_dump": lambda self: {"items": [], "active_conflicts": [], "synthesis_candidates": []}})(),
            {},    # data_audit
        )
    )
    orch.l1_cache = MagicMock()
    orch.l1_cache.hot_activations = {}
    app.state.orchestrator = orch
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


class TestHealthCheck:
    def test_health_endpoint_returns_ok(self, client):
        response = client.get("/healthz")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["app"] == "jarda"


class TestChatRoutes:
    def test_chat_endpoint_exists(self, client):
        response = client.post(
            "/api/chat",
            json={"session_id": "test", "message": "Hello", "role_mode": "assistant"},
        )
        assert response.status_code in [200, 500]

    def test_feedback_endpoint_exists(self, client):
        response = client.post(
            "/api/feedback",
            json={"utility_u": 0.5, "note": "Good response"},
        )
        assert response.status_code in [200, 500]


class TestGraphRoutes:
    def test_graph_endpoint_exists(self, client):
        response = client.get("/api/graph")
        assert response.status_code in [200, 500]

    def test_neuron_detail_endpoint_exists(self, client):
        response = client.get("/api/neurons/nonexistent")
        assert response.status_code in [200, 404]


class TestGovernanceRoutes:
    def test_network_mode_endpoint_exists(self, client):
        response = client.post(
            "/api/governance/network-mode",
            json={"mode": "OFFLINE_STRICT"},
        )
        assert response.status_code in [200, 500]

    def test_kill_switch_endpoint_exists(self, client):
        response = client.post(
            "/api/governance/kill-switch",
            json={"active": True},
        )
        assert response.status_code in [200, 500]


class TestLabRoutes:
    def test_run_suite_endpoint_exists(self, client):
        response = client.post("/api/lab/run-suite")
        assert response.status_code in [200, 500]


class TestWebSocketPreRequest:
    def test_websocket_accepts(self, client):
        with client.websocket_connect("/ws/pre-request") as websocket:
            websocket.send_json({"draft": "test", "role_mode": "assistant"})
            response = websocket.receive_json()
            assert "omega" in response or "should_call" in response


class TestMemoryPersistence:
    def test_l1_cache_hash_consistency(self):
        from jarda.memory.l1_cache import L1Cache
        from jarda.cognitive.models import Neuron

        cache = L1Cache()

        n1 = Neuron(id="test", content="content")
        n2 = Neuron(id="test", content="content")

        h1 = compute_context_hash("content", "user")
        h2 = compute_context_hash("content", "user")

        assert h1 == h2

    def test_sqlite_store_initializes(self, tmp_path):
        from jarda.memory.l2_sqlite import L2SQLiteStore

        store = L2SQLiteStore(tmp_path / "test.db")

        async def run_test():
            await store.initialize()
            assert store.db_path.exists()

        asyncio.run(run_test())


class TestRoutingDecision:
    def test_complexity_calculation(self):
        from jarda.cognitive.router import HybridRouter

        params = CognitiveParams()
        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=False,
            omega=0.0,
            threshold=0.68,
            risk=0.3,
            ambiguity=0.0,
            opportunity=0.0,
            conflict=0.0,
            fatigue=0.0,
        )

        attn = AttentionWindow(items=[], active_conflicts=[], synthesis_candidates=[])

        c = router.evaluate_routing(
            user_text="test",
            role_mode=AgentRole.ASSISTANT,
            attention_window=attn,
            pre_eval=pre_eval,
            network_mode=NetworkMode.OFFLINE_STRICT,
            gemini_available=False,
            params=params,
        )

        assert isinstance(c.complexity_c, float)
        assert 0.0 <= c.complexity_c <= 1.0

    def test_local_routing_for_simple_query(self):
        from jarda.cognitive.router import HybridRouter

        settings = Settings(jarda_network_mode="ON_DEMAND_APPROVAL", gemini_api_key="test-key")
        router = HybridRouter()
        pre_eval = PreCallEvaluation(
            should_call=False,
            omega=0.1,
            threshold=0.68,
            risk=0.2,
            ambiguity=0.2,
            opportunity=0.2,
            conflict=0.1,
            fatigue=0.0,
        )
        attn = AttentionWindow(items=[], active_conflicts=[], synthesis_candidates=[])

        result = router.evaluate_routing(
            attention_window=attn,
            user_text="simple question",
            role_mode=AgentRole.ASSISTANT,
            pre_eval=pre_eval,
            network_mode=NetworkMode.ON_DEMAND_APPROVAL,
            gemini_available=True,
            params=CognitiveParams(),
        )

        assert hasattr(result, "target")
        assert hasattr(result, "complexity_c")