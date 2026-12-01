"""Camada L1: Cache em RAM O(1) por SHA-256 normalizado + ativações quentes (Seção 9.4)."""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set


def normalize_query_text(text: str) -> str:
    """Normaliza consulta textual para indexação determinística em L1."""
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return collapsed


def compute_context_hash(query: str, role_mode: str, scope_tag: str = "default") -> str:
    normalized = f"{role_mode}|{scope_tag}|{normalize_query_text(query)}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class L1ExactEntry:
    key_hash: str
    query_preview: str
    reply: str
    role_mode: str
    supporting_neuron_ids: List[str]
    min_confidence: float
    created_at: float = field(default_factory=time.time)
    hits: int = 0


class L1Cache:
    """Cache de resposta exata O(1) e ativações quentes com invalidação por lineage."""

    def __init__(self, max_entries: int = 2048, ttl_seconds: float = 3600.0) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, L1ExactEntry] = OrderedDict()
        self._neuron_index: Dict[str, Set[str]] = {}
        self.hot_activations: Dict[str, float] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.invalidations: int = 0

    def get_exact(
        self,
        query: str,
        role_mode: str,
        tau_exact: float,
        scope_tag: str = "default",
    ) -> Optional[L1ExactEntry]:
        key = compute_context_hash(query, role_mode, scope_tag)
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None

        if (time.time() - entry.created_at) > self.ttl_seconds:
            self._remove_key(key)
            self.misses += 1
            return None

        if entry.min_confidence < tau_exact:
            self.misses += 1
            return None

        self._entries.move_to_end(key)
        entry.hits += 1
        self.hits += 1
        return entry

    def put_exact(
        self,
        query: str,
        role_mode: str,
        reply: str,
        supporting_neuron_ids: List[str],
        min_confidence: float,
        tau_exact: float,
        scope_tag: str = "default",
    ) -> bool:
        """Armazena em L1 apenas respostas ancoradas com confiança >= tau_exact."""
        if min_confidence < tau_exact:
            return False

        key = compute_context_hash(query, role_mode, scope_tag)
        if key in self._entries:
            self._remove_key(key)

        while len(self._entries) >= self.max_entries:
            oldest_key, _ = self._entries.popitem(last=False)
            self._cleanup_neuron_refs(oldest_key)

        entry = L1ExactEntry(
            key_hash=key,
            query_preview=query[:120],
            reply=reply,
            role_mode=role_mode,
            supporting_neuron_ids=list(supporting_neuron_ids),
            min_confidence=min_confidence,
        )
        self._entries[key] = entry
        for nid in supporting_neuron_ids:
            self._neuron_index.setdefault(nid, set()).add(key)
        return True

    def invalidate_by_neurons(self, neuron_ids: Iterable[str]) -> int:
        """Invalida todas as entradas L1 apoiadas nos neurônios afetados (contenção NELL)."""
        keys_to_remove: Set[str] = set()
        for nid in neuron_ids:
            keys_to_remove.update(self._neuron_index.get(nid, set()))
            self.hot_activations.pop(nid, None)

        for key in keys_to_remove:
            self._remove_key(key)

        self.invalidations += len(keys_to_remove)
        return len(keys_to_remove)

    def clear(self) -> None:
        self._entries.clear()
        self._neuron_index.clear()
        self.hot_activations.clear()

    def update_hot_activations(self, activations: Dict[str, float]) -> None:
        for nid, act in activations.items():
            self.hot_activations[nid] = float(act)

    def _remove_key(self, key: str) -> None:
        self._entries.pop(key, None)
        self._cleanup_neuron_refs(key)

    def _cleanup_neuron_refs(self, key: str) -> None:
        empty_nids: List[str] = []
        for nid, key_set in self._neuron_index.items():
            key_set.discard(key)
            if not key_set:
                empty_nids.append(nid)
        for nid in empty_nids:
            self._neuron_index.pop(nid, None)

    def stats(self) -> Dict[str, float | int]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hot_activations": len(self.hot_activations),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            "invalidations": self.invalidations,
        }
