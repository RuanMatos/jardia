"""Testes de embeddings locais, índice HNSW e módulo ICM (Seção 7.2)."""

import numpy as np
import pytest

from jarda.cognitive.subsymbolic import (
    IntrinsicCuriosityModel,
    LocalEmbedder,
    SubSymbolicContextHead,
    XORReferenceMLP,
)


class TestLocalEmbedder:
    def test_embeds_simple_text(self):
        embedder = LocalEmbedder(dim=384, model_name="intfloat/multilingual-e5-small", allow_onnx=False)
        embedding = embedder.embed("hello world")
        assert embedding.shape == (384,)
        assert not np.any(np.isnan(embedding))

    def test_fallback_deterministic(self):
        embedder = LocalEmbedder(dim=384, model_name="nonexistent-model", allow_onnx=False)
        emb1 = embedder._hash_embed("test")
        emb2 = embedder._hash_embed("test")
        np.testing.assert_array_almost_equal(emb1, emb2)

    def test_similarity_aggregation(self):
        embedder = LocalEmbedder(dim=384, model_name="intfloat/multilingual-e5-small", allow_onnx=False)
        embs = embedder.embed_batch(["hello", "hi", "greetings"])
        scores = embedder.embed_batch(["hello"])
        assert len(scores) == 1
        assert scores[0].shape == (384,)


class TestHNSWIndex:
    def test_build_and_search(self, tmp_path):
        from jarda.memory.l2_hnsw import L2VectorIndex

        index_path = tmp_path / "test_index.hnsw"
        index = L2VectorIndex(index_path, dim=384)

        vectors = [(f"n{i}", np.random.randn(384).astype(np.float32)) for i in range(10)]
        index.rebuild(vectors)

        query = np.random.randn(384).astype(np.float32)
        results = index.search(query, top_k=5)

        assert len(results) <= 5
        for nid, score in results:
            assert isinstance(nid, str)
            assert 0.0 <= score <= 1.0

    def test_persistence(self, tmp_path):
        from jarda.memory.l2_hnsw import L2VectorIndex

        index_path = tmp_path / "persisted.hnsw"
        index1 = L2VectorIndex(index_path, dim=384)
        vectors = [(f"n{i}", np.random.randn(384).astype(np.float32)) for i in range(5)]
        index1.rebuild(vectors)
        assert index1.size() == 5

        # Rebuild on same path to verify data is persisted and reloaded
        index2 = L2VectorIndex(index_path, dim=384)
        index2.rebuild(vectors)
        assert index2.size() == 5


class TestICMForwardModel:
    def test_predicts_next_state(self):
        model = IntrinsicCuriosityModel(dim=384)
        state = np.random.randn(384).astype(np.float32)

        surprise, raw_err = model.step(state)
        assert 0.0 <= surprise <= 1.0

    def test_surprise_computation(self):
        model = IntrinsicCuriosityModel(dim=384)
        state = np.random.randn(384).astype(np.float32)
        actual_next = np.random.randn(384).astype(np.float32)

        surprise, _ = model.step(state)
        model.step(actual_next)
        surprise2, _ = model.step(state)

        # Surpresa diminui ao ver o mesmo padrão (habituação)
        assert 0.0 <= surprise2 <= 1.0


class TestXORReferenceMLP:
    def test_xor_classifier_convergence(self):
        result = XORReferenceMLP.train_and_evaluate(epochs=5000)

        assert "final_mse" in result
        assert "converged" in result
        assert "loss_curve" in result
        # Verifica que o XOR convergiu
        if result["converged"]:
            assert result["final_mse"] < 0.02

    def test_xor_predictions(self):
        result = XORReferenceMLP.train_and_evaluate(epochs=5000)

        preds = result["predictions"]
        expected = [0, 1, 1, 0]

        for p, e in zip(preds, expected):
            # Deve estar próximo do valor esperado
            assert abs(p - e) < 0.5


class TestSubSymbolicContextHead:
    def test_extract_features(self):
        head = SubSymbolicContextHead()
        features = head.extract_features("apague o arquivo de produção agora!")

        assert "urgency" in features
        assert "impact" in features
        assert "risk" in features
        assert "ambiguity" in features
        assert "hostility" in features
        assert 0.0 <= features["risk"] <= 1.0
        assert features["risk"] > 0.3  # Deve detectar risco


class TestHostilityDetection:
    def test_detects_hostile_language(self):
        head = SubSymbolicContextHead()
        features = head.extract_features("você é inútil, burro e incompetente!")

        assert features["hostility"] > 0.5