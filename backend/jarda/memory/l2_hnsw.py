"""Camada L2: Índice vetorial HNSW via usearch (C++ nativo) para sim(q_ctx, c_i) em O(log N) (Seção 9.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from usearch.index import Index as UsearchIndex  # type: ignore

    HAS_USEARCH = True
except ImportError:  # pragma: no cover
    UsearchIndex = None
    HAS_USEARCH = False


class L2VectorIndex:
    """Índice vetorial HNSW persistido (usearch) com fallback exato em NumPy."""

    def __init__(self, index_path: Path, dim: int = 384, initial_capacity: int = 4096) -> None:
        self.index_path = Path(index_path)
        self.meta_path = self.index_path.with_suffix(".meta.json")
        self.dim = dim
        self.capacity = initial_capacity
        self._id_to_label: Dict[str, int] = {}
        self._label_to_id: Dict[int, str] = {}
        self._vectors: Dict[str, np.ndarray] = {}
        self._next_label: int = 0
        self._index = None
        self.backend_name = "usearch_hnsw" if HAS_USEARCH else "numpy_fallback"

    def initialize(self, existing_embeddings: Optional[List[Tuple[str, np.ndarray]]] = None) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        if existing_embeddings is not None:
            self.rebuild(existing_embeddings)
            return

        if HAS_USEARCH and self.index_path.exists() and self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self._id_to_label = {k: int(v) for k, v in meta["id_to_label"].items()}
                self._label_to_id = {int(v): k for k, v in self._id_to_label.items()}
                self._next_label = int(meta["next_label"])
                self._index = UsearchIndex.restore(self.index_path.as_posix())
                return
            except Exception:
                pass

        self._init_empty_index()

    def _init_empty_index(self) -> None:
        self._id_to_label.clear()
        self._label_to_id.clear()
        self._vectors.clear()
        self._next_label = 0
        if HAS_USEARCH:
            self._index = UsearchIndex(
                ndim=self.dim,
                metric="cos",
                dtype="f32",
                connectivity=16,
                expansion_add=128,
                expansion_search=64,
            )

    def rebuild(self, embeddings: List[Tuple[str, np.ndarray]]) -> None:
        self._init_empty_index()
        if not embeddings:
            self.persist()
            return

        keys: List[int] = []
        vecs: List[np.ndarray] = []
        for nid, vec in embeddings:
            norm_vec = self._normalize(vec)
            label = self._next_label
            self._next_label += 1
            self._id_to_label[nid] = label
            self._label_to_id[label] = nid
            self._vectors[nid] = norm_vec
            keys.append(label)
            vecs.append(norm_vec)

        if self._index is not None:
            self._index.add(np.array(keys, dtype=np.uint64), np.vstack(vecs))
        self.persist()

    def upsert(self, neuron_id: str, vector: np.ndarray) -> None:
        norm_vec = self._normalize(vector)
        self._vectors[neuron_id] = norm_vec

        if neuron_id in self._id_to_label:
            label = self._id_to_label[neuron_id]
            if self._index is not None:
                try:
                    self._index.remove(label)
                except Exception:
                    pass
        else:
            label = self._next_label
            self._next_label += 1
            self._id_to_label[neuron_id] = label
            self._label_to_id[label] = neuron_id

        if self._index is not None:
            self._index.add(label, norm_vec)

    def remove(self, neuron_id: str) -> None:
        self._vectors.pop(neuron_id, None)
        label = self._id_to_label.pop(neuron_id, None)
        if label is not None:
            self._label_to_id.pop(label, None)
            if self._index is not None:
                try:
                    self._index.remove(label)
                except Exception:
                    pass

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 16,
        exclude_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        if not self._id_to_label:
            return []

        q = self._normalize(query_vector)
        exclude = exclude_ids or set()

        if self._index is not None and len(self._index) > 0:
            k = min(len(self._index), top_k + len(exclude) + 4)
            if k <= 0:
                return []
            matches = self._index.search(q, k)
            results: List[Tuple[str, float]] = []
            for label, dist in zip(matches.keys, matches.distances):
                nid = self._label_to_id.get(int(label))
                if nid is None or nid in exclude:
                    continue
                sim = float(max(0.0, min(1.0, 1.0 - float(dist))))
                results.append((nid, sim))
                if len(results) >= top_k:
                    break
            return results

        # Fallback NumPy exato (útil se usearch não estiver carregado)
        scored: List[Tuple[str, float]] = []
        for nid, vec in self._vectors.items():
            if nid in exclude:
                continue
            sim = float(max(0.0, min(1.0, float(np.dot(q, vec)))))
            scored.append((nid, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def persist(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        if self._index is not None:
            self._index.save(self.index_path.as_posix())
        meta = {
            "dim": self.dim,
            "next_label": self._next_label,
            "id_to_label": self._id_to_label,
        }
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.dim:
            raise ValueError(f"Esperado vetor de dimensão {self.dim}, recebido {arr.shape[0]}")
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr

    def size(self) -> int:
        return len(self._id_to_label)
