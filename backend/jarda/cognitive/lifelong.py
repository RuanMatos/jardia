"""Aprendizado Contínuo (Seções 7 e 9.3): ICM Curiosidade/Tédio, Active Learning e Consolidação em Dois Tempos."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from jarda.cognitive.math_engine import compute_initial_valence
from jarda.cognitive.models import (
    DEFAULT_DECAY_BY_TYPE,
    EpistemicType,
    Neuron,
    NeuronStatus,
    Synapse,
)
from jarda.cognitive.personality import PersonalityEngine
from jarda.cognitive.subsymbolic import IntrinsicCuriosityModel, LocalEmbedder
from jarda.config import CognitiveParams
from jarda.memory.l1_cache import L1Cache
from jarda.memory.l2_hnsw import L2VectorIndex
from jarda.memory.l2_sqlite import L2SQLiteStore


class LifelongLearner:
    """Gerencia curiosidade ICM, detecção de lacunas (Active Learning) e consolidação Episódico -> Semântico."""

    def evaluate_novelty_and_boredom(
        self,
        embedding: np.ndarray,
        icm: IntrinsicCuriosityModel,
        params: CognitiveParams,
    ) -> Dict[str, float | bool]:
        surprise_s, raw_err = icm.step(embedding, update=True)
        is_bored = surprise_s < params.boredom_threshold
        noise_r = 0.85 if is_bored else max(0.05, 0.35 * (1.0 - surprise_s))
        return {
            "surprise_s": round(surprise_s, 4),
            "raw_prediction_error": round(raw_err, 4),
            "is_boredom": is_bored,
            "noise_r": round(noise_r, 4),
        }

    def build_active_learning_queue(
        self,
        neurons: List[Neuron],
        synapses: List[Synapse],
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        """Identifica lacunas epistêmicas e conflitos para investigação sob autorização de rede."""
        conflict_targets = {s.target_id for s in synapses if s.weight_e < 0.0}
        candidates: List[Dict[str, Any]] = []
        for n in neurons:
            if n.status in (NeuronStatus.INVALIDATED, NeuronStatus.PRUNED):
                continue
            uncertainty = 1.0 - n.confidence
            in_conflict = n.id in conflict_targets
            if n.status == NeuronStatus.NEEDS_REVIEW or (n.epistemic_type == EpistemicType.HIPOTESE and n.weight >= 0.45) or in_conflict:
                priority = round(0.55 * uncertainty + 0.30 * n.weight + (0.25 if in_conflict else 0.0), 4)
                candidates.append(
                    {
                        "neuron_id": n.id,
                        "content": n.content,
                        "epistemic_type": n.epistemic_type.value,
                        "confidence": n.confidence,
                        "status": n.status.value,
                        "in_conflict": in_conflict,
                        "priority": min(1.0, priority),
                        "suggested_query": f"Verificar evidência para: {n.content[:90]}",
                    }
                )
        candidates.sort(key=lambda item: float(item["priority"]), reverse=True)
        return candidates[:limit]

    async def run_batch_consolidation(
        self,
        store: L2SQLiteStore,
        vector_index: L2VectorIndex,
        l1_cache: L1Cache,
        personality: PersonalityEngine,
        embedder: LocalEmbedder,
        params: CognitiveParams,
    ) -> Dict[str, Any]:
        """Janela de consolidação offline (Seção 9.3 e 11.2): filtra hostilidade, consolida memórias e poda ruído."""
        pending = await store.list_pending_episodic()
        created_neurons: List[str] = []
        filtered_out: int = 0
        processed_ids: List[str] = []

        for ev in pending:
            processed_ids.append(ev.id)
            keep, sanitized = personality.filter_for_constructive_consolidation(ev)
            if not keep:
                filtered_out += 1
                continue

            # Episódios consolidados entram como EPISODIO ou HIPOTESE com confiança moderada (nunca FATO automático)
            r_val = compute_initial_valence(
                ev.surprise_s, ev.urgency_u, ev.impact_i, ev.noise_r, params
            )
            ep_type = EpistemicType.EPISODIO
            conf = 0.55
            if "regra:" in sanitized.lower() or "prefiro " in sanitized.lower():
                ep_type = EpistemicType.PREFERENCIA
                conf = 0.72

            neuron = Neuron(
                content=sanitized,
                epistemic_type=ep_type,
                confidence=conf,
                relevance=round(r_val, 4),
                weight=round(max(0.25, min(0.85, r_val)), 4),
                activation=0.25,
                decay_rate=DEFAULT_DECAY_BY_TYPE[ep_type],
                source_type="batch_consolidation",
                source_ref=ev.id,
                generator_model="local",
                created_at=time.time(),
            )
            vec = embedder.embed(neuron.content)
            await store.upsert_neuron(neuron, vec)
            vector_index.upsert(neuron.id, vec)
            created_neurons.append(neuron.id)

        await store.mark_episodic_consolidated(processed_ids)

        # Poda de ruído recorrente (episódios de baixo peso e inativos)
        all_neurons = await store.list_neurons(include_invalidated=False)
        pruned_ids: List[str] = []
        to_update: List[Neuron] = []
        for n in all_neurons:
            if (
                n.epistemic_type == EpistemicType.EPISODIO
                and n.weight <= (params.w_min + 0.02)
                and n.activation < 0.05
                and n.confidence < 0.45
            ):
                n.status = NeuronStatus.PRUNED
                to_update.append(n)
                pruned_ids.append(n.id)
                vector_index.remove(n.id)

        if to_update:
            await store.update_neurons_bulk(to_update)
            l1_cache.invalidate_by_neurons(pruned_ids)

        vector_index.persist()
        return {
            "episodic_processed": len(processed_ids),
            "neurons_consolidated": len(created_neurons),
            "filtered_by_constructive_valence": filtered_out,
            "pruned_noise_neurons": len(pruned_ids),
        }
