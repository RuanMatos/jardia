"""Testes de integração do loop autônomo, endpoints /api/autonomy/* e governança."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from jarda.cognitive.models import EpistemicType, NetworkMode
from jarda.config import CognitiveParams, Settings
from jarda.main import create_app
from jarda.runtime.governance import GovernanceManager
from jarda.runtime.orchestrator import JardaOrchestrator


@pytest.fixture
def autonomy_app():
    settings = Settings(jarda_network_mode="OFFLINE_STRICT")
    app = create_app(settings, allow_onnx=False)

    orch = MagicMock()
    status_state = {
        "running": False,
        "enabled": True,
        "cycle_interval": 60.0,
        "max_actions_per_cycle": 3,
        "min_priority_threshold": 0.6,
        "web_search_auto_approve": True,
        "active_goals": 0,
        "recent_activity_count": 1,
        "last_activity": None,
        "goals": [],
    }
    activity_log = [
        {
            "timestamp": 1700000000.0,
            "cycle_action": 1,
            "trigger_neuron": "n_trigger_1",
            "trigger_priority": 0.85,
            "actions": ["autonomous_synthesize"],
            "created_neurons": ["n_hyp_1"],
        }
    ]

    def _start():
        if status_state["running"]:
            return False
        status_state["running"] = True
        return True

    def _stop():
        if not status_state["running"]:
            return False
        status_state["running"] = False
        return True

    async def _add_goal(goal: str, priority: float = 0.7) -> str:
        goal_id = f"goal_{len(status_state['goals'])}"
        status_state["goals"].append({"id": goal_id, "goal": goal, "priority": priority})
        status_state["active_goals"] = len(status_state["goals"])
        return goal_id

    orch.get_autonomous_status = MagicMock(side_effect=lambda: dict(status_state))
    orch.start_autonomous_loop = MagicMock(side_effect=_start)
    orch.stop_autonomous_loop = MagicMock(side_effect=_stop)
    orch.get_autonomous_activity = MagicMock(side_effect=lambda limit=50: activity_log[-limit:])
    orch.add_autonomous_goal = AsyncMock(side_effect=_add_goal)
    orch.apply_feedback = AsyncMock(return_value={"updated_neurons": 1})

    orch.web_tools = MagicMock()
    orch.web_tools.search = AsyncMock(
        return_value={"ok": False, "queued": True, "reason": "ON_DEMAND_APPROVAL", "approval": {"id": "apr_1", "payload": {"query": "python"}}}
    )
    orch.ollama = MagicMock()
    orch.ollama.model = "qwen2.5-coder:7b"
    orch.ollama.health = AsyncMock(side_effect=lambda: {"available": True, "configured_model": orch.ollama.model})
    orch.settings = settings
    app.state.orchestrator = orch
    return app


@pytest.fixture
def autonomy_client(autonomy_app):
    return TestClient(autonomy_app)


class TestAutonomyRoutes:
    def test_status_start_and_stop(self, autonomy_client):
        res_status = autonomy_client.get("/api/autonomy/status")
        assert res_status.status_code == 200
        assert res_status.json()["running"] is False

        res_start = autonomy_client.post("/api/autonomy/start", json={"enabled": True})
        assert res_start.status_code == 200
        assert res_start.json()["started"] is True
        assert res_start.json()["status"]["running"] is True

        res_stop = autonomy_client.post("/api/autonomy/stop")
        assert res_stop.status_code == 200
        assert res_stop.json()["stopped"] is True
        assert res_stop.json()["status"]["running"] is False

    def test_goal_and_activity_endpoints(self, autonomy_client):
        res_goal = autonomy_client.post(
            "/api/autonomy/goal",
            json={"goal": "Consolidar memórias de Python", "priority": 0.8},
        )
        assert res_goal.status_code == 200
        data = res_goal.json()
        assert data["goal_set"] is True
        assert data["goal_id"] == "goal_0"

        res_act = autonomy_client.get("/api/autonomy/activity?limit=10")
        assert res_act.status_code == 200
        assert len(res_act.json()["activity"]) == 1

    def test_feedback_endpoint_applies_and_validates_timestamp(self, autonomy_client):
        res_ok = autonomy_client.post(
            "/api/autonomy/feedback",
            json={"action_timestamp": 1700000000.0, "utility": 0.9, "note": "útil"},
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["feedback_applied"] is True
        assert res_ok.json()["neuron_ids"] == ["n_hyp_1"]

        res_404 = autonomy_client.post(
            "/api/autonomy/feedback",
            json={"action_timestamp": 12345.0, "utility": -0.5, "note": "inexistente"},
        )
        assert res_404.status_code == 404

    def test_direct_web_search_endpoint(self, autonomy_client):
        res = autonomy_client.post(
            "/api/governance/web-search",
            json={"query": "python", "max_results": 3, "approved_override": False},
        )
        assert res.status_code == 200
        assert res.json()["queued"] is True

    def test_switch_ollama_model_endpoint(self, autonomy_client):
        res = autonomy_client.post(
            "/api/governance/ollama-model",
            json={"model": "qwen3.5:4b"},
        )
        assert res.status_code == 200
        assert res.json()["configured_model"] == "qwen3.5:4b"


class TestAutonomyGovernance:
    def test_offline_strict_blocks_autonomous_web_access(self):
        gov = GovernanceManager(initial_mode=NetworkMode.OFFLINE_STRICT)
        allowed, reason, needs_approval = gov.check_web_access("python async patterns", context="autonomous")
        assert allowed is False
        assert needs_approval is False
        assert "OFFLINE_STRICT" in reason

    def test_kill_switch_blocks_autonomous_web_access(self):
        gov = GovernanceManager(initial_mode=NetworkMode.ASSISTED_CONTINUOUS)
        gov.set_kill_switch(True)
        allowed, reason, needs_approval = gov.check_web_access("python async patterns", context="autonomous")
        assert allowed is False
        assert needs_approval is False
        assert "Kill Switch" in reason


class TestOrchestratorAutonomyLifecycle:
    @pytest.mark.asyncio
    async def test_orchestrator_goal_loop_and_kill_switch(self, tmp_path: Path):
        settings = Settings(
            jarda_data_dir=str(tmp_path / "data"),
            jarda_network_mode="OFFLINE_STRICT",
            cognitive=CognitiveParams(autonomous_cycle_interval=0.05),
        )
        orch = JardaOrchestrator(settings, allow_onnx=False)
        await orch.initialize()

        try:
            goal_id = await orch.add_autonomous_goal("Organizar conceitos do projeto", priority=0.75)
            assert goal_id == "goal_0"
            status = orch.get_autonomous_status()
            assert status["active_goals"] == 1
            assert status["goals"][0]["goal"] == "Organizar conceitos do projeto"

            neurons = await orch.store.list_neurons(include_invalidated=False)
            assert any(
                n.epistemic_type == EpistemicType.PREFERENCIA and "Organizar conceitos do projeto" in n.content
                for n in neurons
            )

            # initialize() already starts the autonomous loop when autonomous_enabled=True
            assert orch.get_autonomous_status()["running"] is True
            assert orch.start_autonomous_loop() is False

            assert orch.stop_autonomous_loop() is True
            assert orch.stop_autonomous_loop() is False
            assert orch.get_autonomous_status()["running"] is False

            assert orch.start_autonomous_loop() is True
            await asyncio.sleep(0.08)
            assert orch.get_autonomous_status()["running"] is True

            assert orch.stop_autonomous_loop() is True
            assert orch.get_autonomous_status()["running"] is False

            # Kill switch must short-circuit _autonomous_cycle
            orch.governance.set_kill_switch(True)
            await orch._autonomous_cycle()
        finally:
            orch.stop_autonomous_loop()
            await orch.close()

    @pytest.mark.asyncio
    async def test_start_autonomous_loop_respects_disabled_flag(self, tmp_path: Path):
        settings = Settings(
            jarda_data_dir=str(tmp_path / "data"),
            jarda_network_mode="OFFLINE_STRICT",
            cognitive=CognitiveParams(autonomous_enabled=False),
        )
        orch = JardaOrchestrator(settings, allow_onnx=False)
        await orch.initialize()
        try:
            assert orch.start_autonomous_loop() is False
            assert orch.get_autonomous_status()["running"] is False
        finally:
            await orch.close()

    @pytest.mark.asyncio
    async def test_autonomous_finding_translates_foreign_text_to_pt_br(self, tmp_path: Path):
        settings = Settings(
            jarda_data_dir=str(tmp_path / "data"),
            jarda_network_mode="OFFLINE_STRICT",
            cognitive=CognitiveParams(autonomous_enabled=False),
        )
        orch = JardaOrchestrator(settings, allow_onnx=False)
        await orch.initialize()
        try:
            assert orch._looks_non_portuguese("The quick brown fox is jumping over the fence") is True
            assert orch._looks_non_portuguese("人工智能记忆系统正在运行") is True
            assert orch._looks_non_portuguese("A arquitetura cognitiva está funcionando em português") is False

            orch.ollama.generate = AsyncMock(
                return_value=type(
                    "GenRes",
                    (),
                    {"ok": True, "text": "O sistema de memória em Python usa SQLite."},
                )()
            )
            neuron = await orch.store_autonomous_finding(
                content="The memory system in Python is using SQLite and vector search.",
                source="web_search:python",
            )
            assert neuron.content == "O sistema de memória em Python usa SQLite."
            orch.ollama.generate.assert_awaited_once()
        finally:
            await orch.close()
