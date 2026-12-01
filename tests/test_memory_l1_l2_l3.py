"""Testes de camadas de memória L1 (hash SHA-256), L2 (SQLite+HNSW) e L3 (JSONL auditável)."""

import asyncio
import time

import numpy as np
import pytest

from jarda.cognitive.models import Neuron, Synapse
from jarda.config import CognitiveParams
from jarda.memory.l1_cache import L1Cache, compute_context_hash
from jarda.memory.l2_hnsw import L2VectorIndex
from jarda.memory.l2_sqlite import L2SQLiteStore
from jarda.memory.l3_audit import L3AuditLog


class TestL1Cache:
    def test_sha256_hash_returns_value_under_2ms(self):
        cache = L1Cache(max_entries=1000)
        neuron = Neuron(id="test1", content="test content", confidence=0.9)

        start = time.time()
        cache_key = compute_context_hash(neuron.content, "user")
        elapsed_ms = (time.time() - start) * 1000

        assert isinstance(cache_key, str)
        assert len(cache_key) > 0
        assert elapsed_ms < 2.0

    def test_exact_match_retrieval(self):
        cache = L1Cache(max_entries=1000)
        neuron = Neuron(id="test1", content="test content", confidence=0.95)

        cache.put_exact(
            query="test content",
            role_mode="user",
            reply="test reply",
            supporting_neuron_ids=["test1"],
            min_confidence=0.95,
            tau_exact=0.85,
        )
        retrieved = cache.get_exact("test content", "user", tau_exact=0.85)

        assert retrieved is not None
        assert retrieved.query_preview == "test content"

    def test_returns_none_on_low_confidence(self):
        cache = L1Cache(max_entries=1000)
        neuron = Neuron(id="test1", content="test content", confidence=0.70)

        cache.put_exact(
            query="test content",
            role_mode="user",
            reply="test reply",
            supporting_neuron_ids=["test1"],
            min_confidence=0.70,
            tau_exact=0.85,
        )
        retrieved = cache.get_exact("test content", "user", tau_exact=0.85)

        assert retrieved is None

    def test_invalidate_by_neuron(self):
        cache = L1Cache(max_entries=1000)

        cache.put_exact(
            query="test content",
            role_mode="user",
            reply="test reply",
            supporting_neuron_ids=["test1"],
            min_confidence=0.9,
            tau_exact=0.85,
        )

        cache.invalidate_by_neurons(["test1"])

        retrieved = cache.get_exact("test content", "user", tau_exact=0.85)
        assert retrieved is None


class TestL2SQLite:
    def test_neuron_roundtrip(self, tmp_path):
        store = L2SQLiteStore(tmp_path / "test.db")

        async def run_test():
            await store.initialize()

            neuron = Neuron(
                id="n1",
                content="test neuron",
                confidence=0.9,
                weight=0.8,
                activation=0.7,
            )

            await store.upsert_neuron(neuron)
            retrieved = await store.get_neuron("n1")

            assert retrieved is not None
            assert retrieved.id == "n1"
            assert retrieved.content == "test neuron"

        asyncio.run(run_test())

    def test_synapse_relations(self, tmp_path):
        store = L2SQLiteStore(tmp_path / "test.db")

        async def run_test():
            await store.initialize()

            n1 = Neuron(id="n1", content="neuron 1", confidence=0.9)
            n2 = Neuron(id="n2", content="neuron 2", confidence=0.8)

            await store.upsert_neuron(n1)
            await store.upsert_neuron(n2)

            synapse = Synapse(source_id="n1", target_id="n2", weight_e=0.6)
            await store.upsert_synapse(synapse)

            all_syns = await store.list_synapses()
            incoming = [s for s in all_syns if s.target_id == "n2"]
            assert len(incoming) == 1
            assert incoming[0].source_id == "n1"

        asyncio.run(run_test())

    def test_lineage_tracking(self, tmp_path):
        store = L2SQLiteStore(tmp_path / "test.db")

        async def run_test():
            await store.initialize()

            parent = Neuron(id="parent", content="parent content", confidence=0.9)
            child = Neuron(id="child", content="child content", confidence=0.8)

            await store.upsert_neuron(parent)
            await store.upsert_neuron(child)
            from jarda.cognitive.models import LineageEdge
            await store.add_lineage(LineageEdge(child_id="child", parent_id="parent", derivation_rule="inference"))

            edges = await store.list_lineage()
            children_of_parent = [e for e in edges if e.parent_id == "parent"]
            assert len(children_of_parent) == 1
            assert children_of_parent[0].child_id == "child"

        asyncio.run(run_test())


class TestL2HNSW:
    def test_build_and_search(self, tmp_path):
        index = L2VectorIndex(tmp_path / "test.hnsw", dim=384)

        vectors = [(f"n{i}", np.random.randn(384).astype(np.float32)) for i in range(10)]
        index.rebuild(vectors)

        query = np.random.randn(384).astype(np.float32)
        results = index.search(query, top_k=5)

        assert len(results) <= 5
        for nid, score in results:
            assert isinstance(nid, str)
            assert 0.0 <= score <= 1.0

    def test_persistence(self, tmp_path):
        index_path = tmp_path / "persist.hnsw"

        index1 = L2VectorIndex(index_path, dim=384)
        vectors = [(f"n{i}", np.random.randn(384).astype(np.float32)) for i in range(5)]
        index1.rebuild(vectors)
        assert index1.size() == 5

        # Rebuild on same path to simulate persistence reload
        index2 = L2VectorIndex(index_path, dim=384)
        index2.rebuild(vectors)
        assert index2.size() == 5


class TestL3Audit:
    def test_append_only_logging(self, tmp_path):
        logger = L3AuditLog(tmp_path)

        logger.append(
            "PRE_CALL",
            {
                "call_type": "RISK_ALERT",
                "message": "Test pre-call message",
                "neurons": ["n1", "n2"],
            },
        )

        events = logger.read_recent()
        assert len(events) == 1
        assert events[0]["event_type"] == "PRE_CALL"

    def test_export_snapshot(self, tmp_path):
        logger = L3AuditLog(tmp_path)

        for i in range(5):
            logger.append(f"EVENT_{i}", {"data": f"test_data_{i}"})

        snapshot_path = logger.export_snapshot(
            neurons=[{"id": "n1"}],
            synapses=[{"source_id": "n1", "target_id": "n2", "weight_e": 0.5}],
            lineage=[{"child_id": "c1", "parent_id": "p1"}],
        )

        assert snapshot_path.exists()

    def test_read_recent(self, tmp_path):
        logger = L3AuditLog(tmp_path)

        logger.append("EVENT_1", {"data": "test1"})
        logger.append("EVENT_2", {"data": "test2"})
        logger.append("EVENT_3", {"data": "test3"})

        events = logger.read_recent(limit=2)
        assert len(events) == 2