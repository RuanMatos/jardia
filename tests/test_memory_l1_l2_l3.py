"""Testes de camadas de memória L1 (hash SHA-256), L2 (SQLite+HNSW) e L3 (JSONL auditável)."""

import pytest
import numpy as np
import time

from jarda.memory.l1_cache import L1Cache
from jarda.memory.l2_hnsw import L2VectorIndex
from jarda.memory.l2_sqlite import L2SQLiteStore
from jarda.memory.l3_audit import L3AuditLog
from jarda.cognitive.models import Neuron, Synapse
from jarda.config import CognitiveParams


class TestL1Cache:
    def test_sha256_hash_returns_value_under_2ms(self):
        cache = L1Cache(max_size=1000)
        neuron = Neuron(id="test1", content="test content", confidence=0.9)

        start = time.time()
        cache_key = cache.compute_hash(neuron)
        elapsed_ms = (time.time() - start) * 1000

        assert isinstance(cache_key, str)
        assert len(cache_key) > 0
        assert elapsed_ms < 2.0

    def test_exact_match_retrieval(self):
        cache = L1Cache(max_size=1000, tau_exact=0.85)
        neuron = Neuron(id="test1", content="test content", confidence=0.95)

        cache.insert(neuron)
        retrieved = cache.get("test1")

        assert retrieved is not None
        assert retrieved.id == "test1"

    def test_returns_none_on_low_confidence(self):
        cache = L1Cache(max_size=1000, tau_exact=0.85)
        neuron = Neuron(id="test1", content="test content", confidence=0.70)

        cache.insert(neuron)
        retrieved = cache.get("test1")

        assert retrieved is None

    def test_invalidate_by_neuron(self):
        cache = L1Cache(max_size=1000)
        neuron = Neuron(id="test1", content="test content", confidence=0.9)

        cache.insert(neuron)
        cache.invalidate_by_neurons(["test1"])

        retrieved = cache.get("test1")
        assert retrieved is None


class TestL2SQLite:
    @pytest.mark.asyncio
    async def test_neuron_roundtrip(self, tmp_path):
        store = L2SQLiteStore(tmp_path / "test.db")
        await store.initialize()

        neuron = Neuron(
            id="n1",
            content="test neuron",
            epistemic_type=1,
            confidence=0.9,
            weight=0.8,
            activation=0.7,
        )

        await store.upsert_neuron(neuron)
        retrieved = await store.get_neuron("n1")

        assert retrieved is not None
        assert retrieved.id == "n1"
        assert retrieved.content == "test neuron"

    @pytest.mark.asyncio
    async def test_synapse_relations(self, tmp_path):
        store = L2SQLiteStore(tmp_path / "test.db")
        await store.initialize()

        n1 = Neuron(id="n1", content="neuron 1", confidence=0.9)
        n2 = Neuron(id="n2", content="neuron 2", confidence=0.8)

        await store.upsert_neuron(n1)
        await store.upsert_neuron(n2)

        synapse = Synapse(source_id="n1", target_id="n2", weight_e=0.6)
        await store.upsert_synapse(synapse)

        incoming = await store.list_incoming("n2")
        assert len(incoming) == 1
        assert incoming[0].source_id == "n1"

    @pytest.mark.asyncio
    async def test_lineage_tracking(self, tmp_path):
        store = L2SQLiteStore(tmp_path / "test.db")
        await store.initialize()

        parent = Neuron(id="parent", content="parent content", confidence=0.9)
        child = Neuron(id="child", content="child content", confidence=0.8)

        await store.upsert_neuron(parent)
        await store.upsert_neuron(child)
        await store.add_lineage(child_id="child", parent_id="parent", derivation_rule="inference")

        children = await store.list_children_of("parent")
        assert len(children) == 1
        assert children[0].child_id == "child"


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
        index1 = L2VectorIndex(tmp_path / "persist.hnsw", dim=384)

        vectors = [(f"n{i}", np.random.randn(384).astype(np.float32)) for i in range(5)]
        index1.rebuild(vectors)

        index2 = L2VectorIndex(tmp_path / "persist.hnsw", dim=384)
        index2.initialize()
        assert index2.size() == 5


class TestL3Audit:
    def test_append_only_logging(self, tmp_path):
        logger = L3AuditLog(tmp_path)

        logger.append("PRE_CALL", {"call_type": "RISK_ALERT", "message": "Test pre-call message", "neurons": ["n1", "n2"]})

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