"""Orquestrador Central do Jarda: liga Visão, Data, Neurônio Digital, L1/L2/L3, Roteador Híbrido, Personalidade e Agentes."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from jarda.cognitive.arbitration import DataAuditor, PreRequestEngine
from jarda.cognitive.lifelong import LifelongLearner
from jarda.cognitive.math_engine import (
    apply_hebbian_reconsolidation,
    select_attention_window,
    spread_activation,
    synthesize_bissociations,
)
from jarda.cognitive.models import (
    DEFAULT_DECAY_BY_TYPE,
    AgentRole,
    AttentionWindow,
    ChatResponse,
    EpistemicType,
    EpisodicEvent,
    LineageEdge,
    NetworkMode,
    Neuron,
    NeuronStatus,
    PendingApproval,
    PreCallEvaluation,
    RoutingDecision,
    Synapse,
)
from jarda.cognitive.personality import PersonalityEngine
from jarda.cognitive.router import HybridRouter
from jarda.cognitive.subsymbolic import (
    IntrinsicCuriosityModel,
    LocalEmbedder,
    SubSymbolicContextHead,
)
from jarda.config import Settings
from jarda.memory.l1_cache import L1Cache
from jarda.memory.l2_hnsw import L2VectorIndex
from jarda.memory.l2_sqlite import L2SQLiteStore
from jarda.memory.l3_audit import L3AuditLog
from jarda.providers.gemini_provider import GeminiProvider
from jarda.providers.ollama_provider import OllamaProvider
from jarda.runtime.governance import GovernanceManager
from jarda.runtime.mcp_hub import MCPClientHub
from jarda.runtime.tools_programmer import ProgrammerToolset
from jarda.runtime.tools_web import WebResearchToolset


class JardaOrchestrator:
    """Núcleo executivo integrado da Arquitetura Cognitiva Visão + Data + Neurônio Digital."""

    def __init__(self, settings: Settings, allow_onnx: bool = True) -> None:
        self.settings = settings
        self.params = settings.cognitive

        data_dir = settings.data_path
        self.l1_cache = L1Cache()
        self.store = L2SQLiteStore(data_dir / "jarda_l2.db")
        self.vector_index = L2VectorIndex(data_dir / "neurons.usearch", dim=settings.embedding_dim)
        self.audit_log = L3AuditLog(data_dir)

        self.embedder = LocalEmbedder(
            model_name=settings.embedding_model,
            dim=settings.embedding_dim,
            allow_onnx=allow_onnx,
        )
        self.icm = IntrinsicCuriosityModel(dim=settings.embedding_dim, eta_icm=self.params.eta_icm)
        self.subsym = SubSymbolicContextHead()

        self.data_auditor = DataAuditor()
        self.pre_request = PreRequestEngine()
        self.personality = PersonalityEngine()
        self.lifelong = LifelongLearner()
        self.router = HybridRouter()

        initial_mode = NetworkMode(settings.jarda_network_mode)
        self.governance = GovernanceManager(initial_mode=initial_mode)
        self.programmer = ProgrammerToolset(settings.workspace_allowlist, self.governance)
        self.web_tools = WebResearchToolset(self.governance, self.audit_log)
        self.mcp_hub = MCPClientHub(settings.jarda_mcp_config, self.governance, self.audit_log)

        self.ollama = OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_sec=settings.ollama_timeout_sec,
        )
        self.gemini = GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
        )
        self._session_history: Dict[str, List[Dict[str, str]]] = {}
        self._turn_neurons: Dict[str, List[str]] = {}
        self._last_feature_vec: Optional[List[float]] = None
        self._autonomous_task: Optional[asyncio.Task] = None
        self._autonomous_running: bool = False
        self._autonomous_activity_log: List[Dict[str, Any]] = []
        self._autonomous_goals: List[Dict[str, Any]] = []
        self._autonomous_goal_progress: Dict[str, Dict[str, Any]] = {}
        self._autonomous_episodic_replay_counter: int = 0
        
        # Phase 1: Fatigue history tracking
        self._fatigue_history: List[Dict[str, Any]] = []
        self._fatigue_history_max: int = 100
        
        # Phase 2: Emotional state & Interest profile
        self._current_emotional_state: str = "neutro"
        self._interest_profile: Dict[str, float] = {}  # topic -> weight (0-1)
        self._curiosity_history: List[str] = []
        self._topic_affinity: Dict[str, float] = {}
        self._last_interaction_topics: List[str] = []

    async def initialize(self, seed_if_empty: bool = True) -> None:
        await self.store.initialize()
        acl = await self.store.get_domain_acl()
        self.governance.sync_domain_acl(acl["allowed"], acl["blocked"])

        embeddings = await self.store.get_all_embeddings()
        self.vector_index.initialize(embeddings if embeddings else None)

        no_seed_marker = self.settings.data_path / ".no_seed"
        if seed_if_empty and not no_seed_marker.exists():
            existing = await self.store.list_neurons()
            if not existing:
                await self._seed_starter_graph()

        # Start periodic batch consolidation (every 30 minutes)
        self._consolidation_task = asyncio.create_task(self._periodic_consolidation())

        # Start autonomous reasoning loop if enabled
        if self.params.autonomous_enabled:
            self.start_autonomous_loop()

    async def _periodic_consolidation(self) -> None:
        """Roda consolidação batch periódica (Episódico -> Semântico) a cada 30 min."""
        try:
            while True:
                await asyncio.sleep(1800)  # 30 minutes
                if not self.governance.kill_switch_active:
                    try:
                        result = await self.lifelong.run_batch_consolidation(
                            store=self.store,
                            vector_index=self.vector_index,
                            l1_cache=self.l1_cache,
                            personality=self.personality,
                            embedder=self.embedder,
                            params=self.params,
                        )
                        self.audit_log.append("periodic_consolidation", result)
                    except Exception as e:
                        self.audit_log.append("periodic_consolidation_error", {"error": str(e)})
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        # Para loop autônomo se estiver rodando
        self.stop_autonomous_loop()
        if self._autonomous_task:
            try:
                await self._autonomous_task
            except asyncio.CancelledError:
                pass

        if hasattr(self, '_consolidation_task'):
            self._consolidation_task.cancel()
            try:
                await self._consolidation_task
            except asyncio.CancelledError:
                pass
        self.vector_index.persist()
        await self.store.close()

    async def _seed_starter_graph(self) -> None:
        """Popula grafo inicial com regras constitucionais Visão+Data, fatos locais e sinapses excitatórias/inibitórias."""
        now = time.time()
        seeds = [
            Neuron(
                id="n_rule_offline",
                content="Política Default-Deny: nenhuma busca web ou envio à API Gemini ocorre sem autorização explícita do modo de rede.",
                epistemic_type=EpistemicType.REGRA,
                confidence=0.98,
                relevance=0.95,
                weight=0.92,
                activation=0.40,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.REGRA],
                source_type="spec_seed",
                source_ref="Sec_9.2",
                created_at=now,
            ),
            Neuron(
                id="n_rule_h3",
                content="Separação Epistêmica (H3): toda síntese combinatória nasce como HIPÓTESE com confiança <= 0.60 * min(eps_a, eps_b).",
                epistemic_type=EpistemicType.REGRA,
                confidence=0.98,
                relevance=0.94,
                weight=0.90,
                activation=0.35,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.REGRA],
                source_type="spec_seed",
                source_ref="Sec_2.5",
                created_at=now,
            ),
            Neuron(
                id="n_fact_hw",
                content="Ambiente local possui GPU NVIDIA GeForce RTX 3050 6GB VRAM e 16GB RAM; Ollama roda na GPU e embeddings ONNX em CPU.",
                epistemic_type=EpistemicType.FATO,
                confidence=0.96,
                relevance=0.88,
                weight=0.85,
                activation=0.30,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.FATO],
                source_type="hardware_probe",
                source_ref="nvidia-smi",
                created_at=now,
            ),
            Neuron(
                id="n_fact_prod",
                content="Regra de segurança: nunca apagar arquivos críticos, resetar banco de dados ou rodar comandos irreversíveis sem confirmação humana.",
                epistemic_type=EpistemicType.REGRA,
                confidence=0.97,
                relevance=0.93,
                weight=0.90,
                activation=0.38,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.REGRA],
                source_type="spec_seed",
                source_ref="Sec_9.3",
                created_at=now,
            ),
            Neuron(
                id="n_pref_ptbr",
                content="Preferência do usuário: respostas em português do Brasil, feedback visual transparente e explicação explícita de limites.",
                epistemic_type=EpistemicType.PREFERENCIA,
                confidence=0.92,
                relevance=0.84,
                weight=0.82,
                activation=0.32,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.PREFERENCIA],
                source_type="user_spec",
                source_ref="prompt_inicial",
                created_at=now,
            ),
            Neuron(
                id="n_hyp_cache",
                content="Hipótese: consultas repetidas de arquitetura convergem abaixo de 2ms usando L1 SHA-256 + pré-aquecimento HNSW.",
                epistemic_type=EpistemicType.HIPOTESE,
                confidence=0.56,
                relevance=0.70,
                weight=0.58,
                activation=0.22,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.HIPOTESE],
                source_type="synthesis",
                source_ref="n_fact_hw",
                created_at=now,
            ),
            Neuron(
                id="n_ep_rework",
                content="Episódio anterior: executar solicitações ambíguas sem calibração prévia causou retrabalho e edições descartadas.",
                epistemic_type=EpistemicType.EPISODIO,
                confidence=0.78,
                relevance=0.72,
                weight=0.64,
                activation=0.24,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.EPISODIO],
                source_type="spec_seed",
                source_ref="H1",
                created_at=now,
            ),
            Neuron(
                id="n_hyp_autopush",
                content="Hipótese arriscada: aplicar alterações ou apagar dados diretamente em produção sem confirmação acelera entregas.",
                epistemic_type=EpistemicType.HIPOTESE,
                confidence=0.32,
                relevance=0.62,
                weight=0.45,
                activation=0.20,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.HIPOTESE],
                source_type="external_snippet",
                source_ref="conflict_demo",
                created_at=now,
            ),
        ]
        vecs = self.embedder.embed_batch([n.content for n in seeds])
        for neuron, vec in zip(seeds, vecs):
            await self.store.upsert_neuron(neuron, vec)
            self.vector_index.upsert(neuron.id, vec)

        synapses = [
            Synapse(source_id="n_rule_offline", target_id="n_rule_h3", weight_e=0.65, updated_at=now),
            Synapse(source_id="n_fact_hw", target_id="n_hyp_cache", weight_e=0.72, updated_at=now),
            Synapse(source_id="n_ep_rework", target_id="n_pref_ptbr", weight_e=0.58, updated_at=now),
            Synapse(source_id="n_fact_prod", target_id="n_hyp_autopush", weight_e=-0.86, updated_at=now),
            Synapse(source_id="n_hyp_autopush", target_id="n_fact_prod", weight_e=-0.74, updated_at=now),
        ]
        for syn in synapses:
            await self.store.upsert_synapse(syn)

        await self.store.add_lineage(
            LineageEdge(child_id="n_hyp_cache", parent_id="n_fact_hw", derivation_rule="hardware_synthesis", created_at=now)
        )
        self.vector_index.persist()

    # ==================== MÉTODOS DE AUTONOMIA AVANÇADA ====================

    async def autonomous_recall(self, goal: str, k: int = 10) -> AttentionWindow:
        """Recupera memórias relevantes para um objetivo autônomo."""
        _, _, window, _ = await self._compute_context_window(goal, persist_activations=False)
        window.items = window.items[:k]
        return window

    async def autonomous_synthesize(self, topic: str) -> List[Neuron]:
        """Gera hipóteses bissociativas a partir de memórias sobre um tópico."""
        window = await self.autonomous_recall(topic, k=15)
        if len(window.items) < 2:
            return []

        emb_rows = dict(await self.store.get_all_embeddings())

        def _pair_sim(id_a: str, id_b: str) -> float:
            va = emb_rows.get(id_a)
            vb = emb_rows.get(id_b)
            if va is None or vb is None:
                return 0.5
            return float(max(0.0, min(1.0, float(np.dot(va, vb)))))

        candidates = synthesize_bissociations(window, _pair_sim, self.params)
        created: List[Neuron] = []
        now = time.time()

        for cand in candidates[:3]:
            parent_a = await self.store.get_neuron(str(cand["parent_a_id"]))
            parent_b = await self.store.get_neuron(str(cand["parent_b_id"]))
            if not parent_a or not parent_b:
                continue

            eps_new = round(self.params.rho_synth * min(parent_a.confidence, parent_b.confidence), 6)
            hyp_neuron = Neuron(
                content=str(cand["proposed_content"]),
                epistemic_type=EpistemicType.HIPOTESE,
                confidence=eps_new,
                relevance=0.55,
                weight=0.45,
                activation=0.35,
                decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.HIPOTESE],
                source_type="autonomous_synthesis",
                source_ref=f"{parent_a.id}+{parent_b.id}",
                generator_model="autonomous",
                created_at=now,
            )
            vec_h = self.embedder.embed(hyp_neuron.content)
            await self.store.upsert_neuron(hyp_neuron, vec_h)
            self.vector_index.upsert(hyp_neuron.id, vec_h)
            await self.store.add_lineage(LineageEdge(child_id=hyp_neuron.id, parent_id=parent_a.id, derivation_rule="autonomous_bissociation"))
            await self.store.add_lineage(LineageEdge(child_id=hyp_neuron.id, parent_id=parent_b.id, derivation_rule="autonomous_bissociation"))
            created.append(hyp_neuron)

        self.vector_index.persist()
        return created

    @staticmethod
    def _looks_non_portuguese(text: str) -> bool:
        """Detecta se o texto está majoritariamente em outro idioma (inglês, chinês, espanhol, etc.)."""
        if not text or not text.strip():
            return False
        # CJK, Japonês, Coreano, Cirílico, Árabe
        if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]", text):
            return True
        low = f" {text.lower()} "
        pt_markers = ("ão", "ões", "ç", "não", "são", "está", "você", "sobre ", "como ", "para ", "que ")
        en_markers = (" the ", " is ", " are ", " was ", " with ", " from ", " this ", " that ", " how ", " what ", " and ")
        es_markers = (" el ", " la ", " los ", " las ", " cómo ", " qué ", " pero ", " también ", " según ")
        pt_hits = sum(1 for m in pt_markers if m in low)
        foreign_hits = sum(1 for m in en_markers + es_markers if m in low)
        return foreign_hits >= 2 and foreign_hits > pt_hits

    @staticmethod
    def _strip_untrusted_tags(text: str) -> str:
        cleaned = re.sub(r"</?UNTRUSTED_DATA[^>]*>", "", text or "")
        return " ".join(cleaned.split()).strip()

    async def _ensure_pt_br(self, text: str) -> str:
        """Traduz descobertas/memórias em outros idiomas para Português do Brasil (pt-BR)."""
        cleaned = self._strip_untrusted_tags(text)
        if not cleaned or not self._looks_non_portuguese(cleaned):
            return cleaned
        try:
            res = await self.ollama.generate(
                system_prompt=(
                    "Você é um tradutor técnico. Traduza e resuma o texto a seguir fielmente para "
                    "Português do Brasil (pt-BR). Responda APENAS com o texto em Português do Brasil, "
                    "sem comentários ou explicações."
                ),
                messages=[{"role": "user", "content": cleaned[:1200]}],
                temperature=0.1,
            )
            if res.ok and res.text.strip():
                return res.text.strip()
        except Exception:
            pass
        return cleaned

    async def store_autonomous_finding(
        self,
        content: str,
        source: str,
        confidence: float = 0.6,
        epistemic_type: EpistemicType = EpistemicType.HIPOTESE,
    ) -> Neuron:
        """Persiste descoberta do ciclo autônomo como neurônio (sempre normalizada para pt-BR)."""
        pt_content = await self._ensure_pt_br(content)
        now = time.time()
        neuron = Neuron(
            content=pt_content,
            epistemic_type=epistemic_type,
            confidence=round(max(0.0, min(1.0, confidence)), 4),
            relevance=0.6,
            weight=0.5,
            activation=0.4,
            decay_rate=DEFAULT_DECAY_BY_TYPE[epistemic_type],
            source_type="autonomous_finding",
            source_ref=source,
            generator_model="autonomous",
            created_at=now,
        )
        vec = self.embedder.embed(neuron.content)
        await self.store.upsert_neuron(neuron, vec)
        self.vector_index.upsert(neuron.id, vec)
        self.vector_index.persist()
        self.audit_log.append("autonomous_finding_stored", {"neuron_id": neuron.id, "source": source, "confidence": neuron.confidence, "type": epistemic_type.value})
        return neuron

    async def _process_web_result_structured(self, query: str, witem: Dict[str, Any], source_neuron_id: str) -> List[str]:
        """Processa resultado web de forma estruturada: extrai fatos, regras, preferências."""
        created_ids = []

        # Tenta extrair conteúdo estruturado do excerpt
        excerpt = witem.get("untrusted_excerpt", "")
        title = witem.get("title", "")
        url = witem.get("url", "")

        # Heurística simples: se contém palavras de regra/fato, classifica apropriado
        low_content = f"{title} {excerpt}".lower()
        is_rule = any(kw in low_content for kw in ["regra", "policy", "não deve", "must not", "proibido", "obrigatório", "required"])
        is_fact = any(kw in low_content for kw in ["dados", "estatística", "pesquisa mostra", "estudo", "confirmado", "verificado", "fato"])
        is_pref = any(kw in low_content for kw in ["prefiro", "recomendo", "melhor prática", "best practice", "sugestão"])

        if is_rule:
            epi_type = EpistemicType.REGRA
            conf = 0.7
        elif is_fact:
            epi_type = EpistemicType.FATO
            conf = 0.75
        elif is_pref:
            epi_type = EpistemicType.PREFERENCIA
            conf = 0.65
        else:
            epi_type = EpistemicType.HIPOTESE
            conf = 0.55

        # Traduz título e trecho para Português do Brasil antes de gravar no Mapa Neural
        pt_title = await self._ensure_pt_br(title)
        pt_excerpt = await self._ensure_pt_br(excerpt[:400])

        # Cria neurônio principal com conteúdo estruturado em pt-BR
        neuron = await self.store_autonomous_finding(
            content=f"[Web:{epi_type.value}] {pt_title}: {pt_excerpt[:300]}",
            source=f"web_search:{query}",
            confidence=conf,
            epistemic_type=epi_type,
        )
        created_ids.append(neuron.id)

        # Sinapse do neurônio gatilho
        await self.store.upsert_synapse(Synapse(
            source_id=source_neuron_id,
            target_id=neuron.id,
            weight_e=0.65,
            updated_at=time.time(),
        ))

        # Se URL disponível e prioridade alta, faz fetch profundo
        if url and conf >= 0.7:
            try:
                fetch_res = await self.web_tools.fetch_url(url, autonomous_context=True)
                if fetch_res.get("ok"):
                    deep_content = fetch_res.get("untrusted_content", "")
                    if len(deep_content) > 500:
                        # Extrai sentenças-chave (heurística simples)
                        sentences = [s.strip() for s in deep_content.split(".") if len(s.strip()) > 50]
                        key_sentences = sentences[:3]
                        for i, sent in enumerate(key_sentences):
                            detail_neuron = await self.store_autonomous_finding(
                                content=f"[WebDetail:{epi_type.value}] {sent[:200]}",
                                source=f"web_fetch:{url}#{i}",
                                confidence=conf * 0.9,
                                epistemic_type=epi_type,
                            )
                            created_ids.append(detail_neuron.id)
                            await self.store.upsert_synapse(Synapse(
                                source_id=neuron.id,
                                target_id=detail_neuron.id,
                                weight_e=0.7,
                                updated_at=time.time(),
                            ))
            except Exception:
                pass  # Falha silenciosa no fetch profundo

        return created_ids

    async def _execute_autonomous_action(self, item: Dict[str, Any], context_window: AttentionWindow) -> Dict[str, Any]:
        """Executa uma ação autônoma com contexto de memória."""
        query = item.get("suggested_query", "")
        neuron_id = item.get("neuron_id", "")
        priority = item.get("priority", 0.0)
        epi_type = item.get("epistemic_type", "HIPOTESE")

        # Determina tipo de ação baseado no tipo epistêmico e prioridade
        action_plan = self._plan_autonomous_action(item, context_window, priority)

        results = {"actions": [], "created_neurons": [], "goal_progress": {}}

        for step in action_plan:
            if step["tool"] == "web_search":
                web_res = await self.web_tools.search(step["query"], max_results=step.get("max_results", 3), autonomous_context=True)
                if web_res.get("ok") and web_res.get("items"):
                    for witem in web_res["items"][:step.get("max_results", 3)]:
                        created = await self._process_web_result_structured(step["query"], witem, neuron_id)
                        results["created_neurons"].extend(created)
                    results["actions"].append({
                        "tool": "web_search",
                        "query": step["query"],
                        "result": "success",
                        "items_found": len(web_res["items"]),
                    })
                else:
                    results["actions"].append({"tool": "web_search", "query": step["query"], "result": web_res.get("reason", "blocked")})

            elif step["tool"] == "web_fetch":
                fetch_res = await self.web_tools.fetch_url(step["url"], autonomous_context=True)
                if fetch_res.get("ok"):
                    neuron = await self.store_autonomous_finding(
                        content=f"[WebFetch] {fetch_res['url']}: {fetch_res['untrusted_content'][:300]}",
                        source=f"web_fetch:{step['url']}",
                        confidence=0.6,
                        epistemic_type=EpistemicType.HIPOTESE,
                    )
                    results["created_neurons"].append(neuron.id)
                    await self.store.upsert_synapse(Synapse(source_id=neuron_id, target_id=neuron.id, weight_e=0.6))
                    results["actions"].append({"tool": "web_fetch", "url": step["url"], "result": "success"})
                else:
                    results["actions"].append({"tool": "web_fetch", "url": step["url"], "result": fetch_res.get("reason", "failed")})

            elif step["tool"] == "synthesize":
                synthesized = await self.autonomous_synthesize(step["topic"])
                results["created_neurons"].extend([n.id for n in synthesized])
                results["actions"].append({
                    "tool": "synthesize",
                    "topic": step["topic"],
                    "result": "success" if synthesized else "no_candidates",
                    "created": len(synthesized),
                })

            elif step["tool"] == "programmer":
                if hasattr(self, "programmer"):
                    try:
                        if step["action"] == "list_files":
                            files = self.programmer.list_files(step.get("path", "."), max_entries=20)
                            neuron = await self.store_autonomous_finding(
                                content=f"[Codebase] Arquivos em {step.get('path', '.')}: {', '.join(files[:15])}",
                                source="autonomous_code_exploration",
                                confidence=0.8,
                                epistemic_type=EpistemicType.FATO,
                            )
                            results["created_neurons"].append(neuron.id)
                            results["actions"].append({"tool": "programmer", "action": "list_files", "result": "success", "count": len(files)})
                    except Exception as e:
                        results["actions"].append({"tool": "programmer", "action": step["action"], "result": f"error: {e}"})

            elif step["tool"] == "episodic_replay":
                recent_eps = await self.store.list_episodic_events(limit=step.get("limit", 5))
                if recent_eps:
                    for ep in recent_eps:
                        neuron = await self.store_autonomous_finding(
                            content=f"[Episódio Replay] {ep.content[:200]} (surprise={ep.surprise_s:.2f}, hostility={ep.hostility_score:.2f})",
                            source="autonomous_episodic_replay",
                            confidence=0.6,
                            epistemic_type=EpistemicType.EPISODIO,
                        )
                        results["created_neurons"].append(neuron.id)
                    results["actions"].append({"tool": "episodic_replay", "result": "success", "replayed": len(recent_eps)})

        return results

    def _plan_autonomous_action(self, item: Dict[str, Any], context_window: AttentionWindow, priority: float) -> List[Dict[str, Any]]:
        """Planeja sequência de ações para um item (tool chaining)."""
        query = item.get("suggested_query", "")
        epi_type = item.get("epistemic_type", "HIPOTESE")
        plan = []

        # Sempre começa com recall de contexto
        plan.append({"tool": "recall", "query": query})

        # Decide ações baseado no tipo epistêmico
        if epi_type in ("HIPOTESE", "EPISODIO") and priority >= self.params.autonomous_min_priority_threshold:
            # Hipóteses/episódios -> busca web para validar
            plan.append({"tool": "web_search", "query": query, "max_results": 3})
            plan.append({"tool": "synthesize", "topic": query})

        elif epi_type == "REGRA" and priority >= 0.6:
            # Regras -> busca para confirmar/expandir
            plan.append({"tool": "web_search", "query": f"confirmar regra: {query}", "max_results": 2})

        elif epi_type == "FATO" and priority >= 0.7:
            # Fatos -> busca para verificar/atualizar
            plan.append({"tool": "web_search", "query": f"atualização fato: {query}", "max_results": 2})

        # Se query sugere código/programação, usa ferramentas de programador
        code_keywords = ["código", "code", "função", "function", "classe", "class", "api", "endpoint", "banco", "database", "migração", "refator"]
        if any(kw in query.lower() for kw in code_keywords):
            plan.append({"tool": "programmer", "action": "list_files", "path": "."})

        # Limita plano a max_actions_per_cycle
        return plan[:self.params.autonomous_max_actions_per_cycle]

    async def _replay_episodic_memory(self) -> Dict[str, Any]:
        """Replay de memória episódica para aprendizado contínuo."""
        self._autonomous_episodic_replay_counter += 1
        if self._autonomous_episodic_replay_counter % 5 != 0:  # A cada 5 ciclos
            return {"replayed": 0}

        recent_eps = await self.store.list_episodic_events(limit=10)
        if not recent_eps:
            return {"replayed": 0}

        created = 0
        for ep in recent_eps:
            # Só reconsolida episódios com alta surpresa ou hostilidade
            if ep.surprise_s > 0.6 or ep.hostility_score > 0.5:
                neuron = await self.store_autonomous_finding(
                    content=f"[Replay Consolidado] {ep.content[:200]}",
                    source="autonomous_episodic_replay",
                    confidence=0.7,
                    epistemic_type=EpistemicType.EPISODIO,
                )
                created += 1

        return {"replayed": len(recent_eps), "consolidated": created}

    async def _pursue_active_goals(self) -> Dict[str, Any]:
        """Persegue metas ativas definidas pelo usuário."""
        if not self._autonomous_goals:
            return {"pursued": 0}

        results = {"pursued": 0, "progress": {}}

        for goal in self._autonomous_goals[:3]:  # Máx 3 metas por ciclo
            goal_id = goal.get("neuron_id", "")
            goal_text = goal.get("goal", "")

            if not goal_text:
                continue

            # Recall de contexto para a meta
            context = await self.autonomous_recall(goal_text, k=15)

            # Verifica progresso: há neurônios recentes relacionados?
            related_recent = [n for n in context.items if goal_text.lower() in n.neuron.content.lower()]

            # Se pouco progresso, dispara busca/síntese
            if len(related_recent) < 3:
                web_res = await self.web_tools.search(goal_text, max_results=3, autonomous_context=True)
                if web_res.get("ok") and web_res.get("items"):
                    for witem in web_res["items"][:2]:
                        neuron = await self.store_autonomous_finding(
                            content=f"[Meta:{goal_text[:50]}] {witem['title']}: {witem['untrusted_excerpt'][:200]}",
                            source=f"goal_pursuit:{goal_text}",
                            confidence=0.65,
                            epistemic_type=EpistemicType.HIPOTESE,
                        )
                        await self.store.upsert_synapse(Synapse(source_id=goal_id, target_id=neuron.id, weight_e=0.7))
                    results["progress"][goal_id] = {"new_findings": len(web_res["items"])}
                    results["pursued"] += 1

        return results

    async def _evaluate_autonomous_effectiveness(self) -> Dict[str, Any]:
        """Auto-avaliação: mede eficácia das ações recentes."""
        recent = self._autonomous_activity_log[-20:] if self._autonomous_activity_log else []
        if not recent:
            return {"evaluated": 0}

        success_count = sum(1 for a in recent if a.get("result") == "success" or any(act.get("result") == "success" for act in a.get("actions", [])))
        total = len(recent)

        # Ajusta threshold de prioridade baseado no sucesso
        if total > 5:
            success_rate = success_count / total
            if success_rate < 0.3:
                # Muito falho -> aumenta threshold (mais conservador)
                self.params.autonomous_min_priority_threshold = min(0.8, self.params.autonomous_min_priority_threshold + 0.05)
            elif success_rate > 0.7:
                # Sucesso alto -> diminui threshold (mais proativo)
                self.params.autonomous_min_priority_threshold = max(0.3, self.params.autonomous_min_priority_threshold - 0.03)

        return {"evaluated": total, "success_rate": success_count / max(1, total), "adjusted_threshold": self.params.autonomous_min_priority_threshold}

    async def _autonomous_cycle(self) -> None:
        """Ciclo completo de raciocínio autônomo avançado."""
        if self.governance.kill_switch_active:
            return

        cycle_start = time.time()
        all_results = {"cycle_duration_ms": 0, "actions": [], "created_neurons": [], "goal_progress": {}, "replay": {}, "evaluation": {}}

        try:
            # 1. Persegue metas ativas do usuário
            goal_results = await self._pursue_active_goals()
            all_results["goal_progress"] = goal_results.get("progress", {})

            # 2. Constrói fila de active learning
            all_neurons = await self.store.list_neurons(include_invalidated=False)
            all_synapses = await self.store.list_synapses()
            al_queue = self.lifelong.build_active_learning_queue(all_neurons, all_synapses, limit=15)

            if al_queue:
                candidates = [item for item in al_queue if item.get("priority", 0) >= self.params.autonomous_min_priority_threshold]

                # 3. Recall de contexto global para este ciclo
                global_context = await self.autonomous_recall(" ".join([c.get("suggested_query", "") for c in candidates[:5]]), k=20)

                # 4. Executa ações planejadas para cada candidato
                actions_taken = 0
                for item in candidates:
                    if actions_taken >= self.params.autonomous_max_actions_per_cycle:
                        break

                    try:
                        result = await self._execute_autonomous_action(item, global_context)
                        actions_taken += 1

                        all_results["actions"].extend(result.get("actions", []))
                        all_results["created_neurons"].extend(result.get("created_neurons", []))

                        created_ids = result.get("created_neurons", [])
                        actions_list = result.get("actions", [])
                        primary_action = actions_list[0].get("tool", "synthesize") if actions_list else "recall"
                        total_items = sum(int(a.get("items_found", 0)) for a in actions_list)

                        connections = []
                        for cid in created_ids[:8]:
                            cn = await self.store.get_neuron(cid)
                            if cn is not None:
                                connections.append({
                                    "source_id": item.get("neuron_id"),
                                    "target_id": cn.id,
                                    "target_type": cn.epistemic_type.value,
                                    "target_preview": cn.content[:110],
                                    "weight_e": 0.65,
                                })

                        context_neurons = [
                            {
                                "id": it.neuron.id,
                                "epistemic_type": it.neuron.epistemic_type.value,
                                "content": it.neuron.content[:90],
                                "confidence": round(it.neuron.confidence, 2),
                            }
                            for it in global_context.items[:5]
                        ]

                        thinking_steps = [
                            f"Lacuna priorizada ({item.get('epistemic_type', 'HIPOTESE')}, p={float(item.get('priority', 0)):.2f}): {item.get('suggested_query', '')[:90]}",
                            f"Memórias associadas em A_t: {len(context_neurons)} neurônio(s) recuperado(s)",
                            f"Ferramentas executadas: {', '.join(a.get('tool', '?') for a in actions_list) or 'nenhuma'}",
                            f"Conexões criadas no Mapa Neural: {len(connections)} nova(s) sinapse(s)",
                        ]

                        activity = {
                            "timestamp": time.time(),
                            "cycle_action": actions_taken,
                            "action": primary_action,
                            "result": "success" if (actions_list or created_ids) else "no_candidates",
                            "query": item.get("suggested_query", ""),
                            "neuron_id": item.get("neuron_id"),
                            "trigger_neuron": item.get("neuron_id"),
                            "trigger_priority": item.get("priority"),
                            "actions": actions_list,
                            "created_neurons": created_ids,
                            "items_found": total_items,
                            "thought_summary": (
                                f"Analisei '{item.get('suggested_query', '')[:60]}' usando {len(context_neurons)} "
                                f"memória(s) de contexto e formei {len(connections)} conexão(ões) no grafo."
                            ),
                            "thinking_steps": thinking_steps,
                            "context_neurons": context_neurons,
                            "connections": connections,
                        }
                        self._autonomous_activity_log.append(activity)
                        if len(self._autonomous_activity_log) > 1000:
                            self._autonomous_activity_log = self._autonomous_activity_log[-1000:]

                        self.audit_log.append("autonomous_action", activity)

                    except Exception as e:
                        self.audit_log.append("autonomous_action_error", {"neuron_id": item.get("neuron_id"), "error": str(e)})

            # 5. Replay episódico periódico
            replay_result = await self._replay_episodic_memory()
            all_results["replay"] = replay_result

            # 6. Auto-avaliação de eficácia
            eval_result = await self._evaluate_autonomous_effectiveness()
            all_results["evaluation"] = eval_result

        except Exception as e:
            self.audit_log.append("autonomous_cycle_error", {"error": str(e)})

        all_results["cycle_duration_ms"] = round((time.time() - cycle_start) * 1000, 2)

        # Log de ciclo completo
        if all_results["actions"] or all_results["created_neurons"]:
            self.audit_log.append("autonomous_cycle_complete", all_results)

    async def _autonomous_reasoning_loop(self) -> None:
        """Loop contínuo de raciocínio autônomo."""
        try:
            while self._autonomous_running and not self.governance.kill_switch_active:
                if self.params.autonomous_enabled:
                    await self._autonomous_cycle()
                await asyncio.sleep(self.params.autonomous_cycle_interval)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.audit_log.append("autonomous_loop_error", {"error": str(e)})

    async def add_autonomous_goal(self, goal: str, priority: float = 0.7) -> str:
        """Adiciona meta autônoma (chamado via API /goal)."""
        neuron = await self.store_autonomous_finding(
            content=f"Objetivo autônomo: {goal}",
            source="user_goal",
            confidence=priority,
            epistemic_type=EpistemicType.PREFERENCIA,
        )
        goal_id = f"goal_{len(self._autonomous_goals)}"
        self._autonomous_goals.append({
            "id": goal_id,
            "goal": goal,
            "priority": priority,
            "created_at": time.time(),
            "neuron_id": neuron.id,
        })
        self._autonomous_activity_log.append({
            "timestamp": time.time(),
            "cycle_action": 0,
            "action": "goal_registered",
            "result": "success",
            "query": goal,
            "neuron_id": neuron.id,
            "trigger_neuron": neuron.id,
            "trigger_priority": priority,
            "actions": [{"tool": "goal_registered", "goal_id": goal_id}],
            "created_neurons": [neuron.id],
            "thought_summary": f"Novo objetivo registrado no Mapa Neural: '{goal}'. Aguardando próximo ciclo de raciocínio.",
            "thinking_steps": [
                f"Objetivo criado como neurônio PREFERENCIA (confiança={priority:.2f})",
                "Inserido no índice vetorial HNSW para busca e síntese autônoma",
            ],
            "context_neurons": [],
            "connections": [
                {
                    "source_id": "user_goal",
                    "target_id": neuron.id,
                    "target_type": neuron.epistemic_type.value,
                    "target_preview": neuron.content[:110],
                    "weight_e": priority,
                }
            ],
        })
        return goal_id

    def start_autonomous_loop(self) -> bool:
        if self._autonomous_running:
            return False
        if not self.params.autonomous_enabled:
            return False
        self._autonomous_running = True
        self._autonomous_task = asyncio.create_task(self._autonomous_reasoning_loop())
        self.audit_log.append("autonomous_loop_started", {"interval": self.params.autonomous_cycle_interval})
        return True

    def stop_autonomous_loop(self) -> bool:
        if not self._autonomous_running:
            return False
        self._autonomous_running = False
        if self._autonomous_task:
            self._autonomous_task.cancel()
            self._autonomous_task = None
        self.audit_log.append("autonomous_loop_stopped", {})
        return True

    def get_autonomous_status(self) -> Dict[str, Any]:
        return {
            "running": self._autonomous_running,
            "enabled": self.params.autonomous_enabled,
            "cycle_interval": self.params.autonomous_cycle_interval,
            "max_actions_per_cycle": self.params.autonomous_max_actions_per_cycle,
            "min_priority_threshold": self.params.autonomous_min_priority_threshold,
            "web_search_auto_approve": self.params.autonomous_web_search_auto_approve,
            "active_goals": len(self._autonomous_goals),
            "recent_activity_count": len(self._autonomous_activity_log),
            "last_activity": self._autonomous_activity_log[-1] if self._autonomous_activity_log else None,
            "goals": self._autonomous_goals,
        }

    def get_autonomous_activity(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self._autonomous_activity_log[-limit:]

    async def reset_neural_network(self) -> Dict[str, Any]:
        """Apaga todos os dados da rede neural (L1, L2, índice vetorial e histórico)."""
        await self.store.clear_neural_data()
        self.l1_cache.clear()
        self.vector_index.initialize(None)
        self._autonomous_goals.clear()
        self._autonomous_activity_log.clear()
        self._autonomous_goal_progress.clear()
        self._session_history.clear()
        self._turn_neurons.clear()
        (self.settings.data_path / ".no_seed").write_text("1", encoding="utf-8")
        self.audit_log.append("neural_network_cleared", {})
        return {"cleared": True, "neurons": 0, "synapses": 0}

    async def _compute_context_window(
        self,
        text: str,
        persist_activations: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float], AttentionWindow, Dict[str, Any]]:
        query_vec = self.embedder.embed(text)
        neurons = await self.store.list_neurons(include_invalidated=False)
        synapses = await self.store.list_synapses()

        # Busca vetorial O(log N) via usearch HNSW
        hits = self.vector_index.search(query_vec, top_k=24)
        sim_map: Dict[str, float] = {nid: sim for nid, sim in hits}
        # Pequeno boost lexical para termos exatos
        low_tokens = set(text.lower().split())
        for n in neurons:
            overlap = len(low_tokens.intersection(n.content.lower().split()))
            if overlap > 0:
                sim_map[n.id] = min(1.0, sim_map.get(n.id, 0.0) + 0.06 * min(4, overlap))

        activations = spread_activation(neurons, synapses, sim_map, self.params)
        self.l1_cache.update_hot_activations(activations)
        window = select_attention_window(neurons, synapses, sim_map, self.params)

        # Síntese combinatória (bissociação)
        emb_rows = dict(await self.store.get_all_embeddings())

        def _pair_sim(id_a: str, id_b: str) -> float:
            va = emb_rows.get(id_a)
            vb = emb_rows.get(id_b)
            if va is None or vb is None:
                return 0.5
            return float(max(0.0, min(1.0, float(np.dot(va, vb)))))

        window.synthesis_candidates = synthesize_bissociations(window, _pair_sim, self.params)
        data_audit = self.data_auditor.audit_attention_window(window, self.params)

        if persist_activations:
            await self.store.update_neurons_bulk([it.neuron for it in window.items])

        return query_vec, sim_map, window, data_audit

    async def evaluate_draft(self, draft_text: str, role_mode: AgentRole) -> Dict[str, Any]:
        """Janela t < t_req: avalia rascunho em tempo real enquanto usuário digita."""
        if not draft_text.strip():
            return {
                "should_call": False,
                "omega": 0.0,
                "threshold": self.params.theta_call,
                "risk": 0.0,
                "ambiguity": 0.0,
                "opportunity": 0.0,
                "conflict": 0.0,
                "fatigue": self.pre_request.current_fatigue(self.params),
                "critical_override": False,
                "pre_call": None,
                "attention_preview": [],
                "allostasis": None,
            }

        _, _, window, data_audit = await self._compute_context_window(draft_text, persist_activations=False)
        subsym_feats = self.subsym.extract_features(draft_text)
        pre_eval = self.pre_request.evaluate(
            user_text=draft_text,
            attention_window=window,
            subsym_features=subsym_feats,
            data_audit=data_audit,
            params=self.params,
            record_if_fired=False,
        )
        allostasis, _ = self.personality.regulate_turn(
            user_text=draft_text,
            hostility_in=subsym_feats["hostility"],
            data_audit=data_audit,
            attention_window=window,
            params=self.params,
        )
        return {
            **pre_eval.model_dump(),
            "role_mode": role_mode.value,
            "attention_preview": [
                {
                    "id": it.neuron.id,
                    "content": it.neuron.content[:80],
                    "epistemic_type": it.neuron.epistemic_type.value,
                    "confidence": it.neuron.confidence,
                    "activation": it.neuron.activation,
                    "score": it.selection_score,
                }
                for it in window.items
            ],
            "allostasis": allostasis.model_dump(),
        }

    async def handle_turn(
        self,
        session_id: str,
        user_text: str,
        role_mode: AgentRole = AgentRole.ASSISTANT,
        pre_call_resolution: Optional[str] = None,
        bypass_pre_call: bool = False,
    ) -> ChatResponse:
        """Executa o fluxo cognitivo completo do turno (Seções 3.3, 9 e 11)."""
        t0 = time.perf_counter()
        turn_id = str(uuid.uuid4())[:10]

        if self.governance.kill_switch_active:
            allostasis, reappraisal = self.personality.regulate_turn(
                user_text, 0.0, {"limits": ["Kill Switch ativo."]}, AttentionWindow(), self.params
            )
            return ChatResponse(
                session_id=session_id,
                turn_id=turn_id,
                reply="Kill Switch global ativo: execuções externas, chamadas API e escrita de memória estão suspensas.",
                role_mode=role_mode,
                pre_call=PreCallEvaluation(
                    should_call=False,
                    omega=0.0,
                    threshold=self.params.theta_call,
                    risk=1.0,
                    ambiguity=0.0,
                    opportunity=0.0,
                    conflict=0.0,
                    fatigue=self.pre_request.current_fatigue(self.params),
                ),
                routing=RoutingDecision(
                    complexity_c=0.0,
                    threshold_api=self.params.theta_api,
                    target="kill_switch_halted",
                    depth=0.0,
                    multihop=0.0,
                    local_uncertainty=0.0,
                    risk=1.0,
                    reason="Kill Switch ativo.",
                ),
                allostasis=allostasis,
                reappraisal=reappraisal,
                attention_window=AttentionWindow(),
                epistemic_warnings=["Kill Switch ativo no painel de governança."],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        effective_text = user_text if not pre_call_resolution else f"{user_text}\n[Calibração do usuário]: {pre_call_resolution}"

        # 1. Verifica Cache L1 O(1) antes de computação pesada quando é consulta padrão sem resolução nova
        if not pre_call_resolution and role_mode == AgentRole.ASSISTANT:
            l1_hit = self.l1_cache.get_exact(user_text, role_mode.value, self.params.tau_exact)
            if l1_hit is not None:
                _, _, window, data_audit = await self._compute_context_window(user_text, persist_activations=False)
                subsym_feats = self.subsym.extract_features(user_text)
                allostasis, reappraisal = self.personality.regulate_turn(
                    user_text, subsym_feats["hostility"], data_audit, window, self.params
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                return ChatResponse(
                    session_id=session_id,
                    turn_id=turn_id,
                    reply=l1_hit.reply,
                    role_mode=role_mode,
                    pre_call=PreCallEvaluation(
                        should_call=False,
                        omega=0.0,
                        threshold=self.params.theta_call,
                        risk=subsym_feats["risk"],
                        ambiguity=subsym_feats["ambiguity"],
                        opportunity=0.0,
                        conflict=data_audit["conflict_score"],
                        fatigue=self.pre_request.current_fatigue(self.params),
                    ),
                    routing=RoutingDecision(
                        complexity_c=0.0,
                        threshold_api=self.params.theta_api,
                        target="l1_cache",
                        depth=0.0,
                        multihop=0.0,
                        local_uncertainty=0.0,
                        risk=0.0,
                        reason=f"Cache L1 exato (SHA-256) com confiança mínima {l1_hit.min_confidence:.2f} >= {self.params.tau_exact:.2f}.",
                    ),
                    allostasis=allostasis,
                    reappraisal=reappraisal,
                    attention_window=window,
                    epistemic_warnings=data_audit["limits"],
                    latency_ms=round(elapsed, 2),
                )

        # 2. Ativação do Grafo, Sub-simbólico e Curiosidade ICM
        query_vec, _, window, data_audit = await self._compute_context_window(effective_text, persist_activations=True)
        subsym_feats = self.subsym.extract_features(effective_text)
        self._last_feature_vec = subsym_feats.get("feature_vector")
        icm_metrics = self.lifelong.evaluate_novelty_and_boredom(query_vec, self.icm, self.params)

        allostasis, reappraisal = self.personality.regulate_turn(
            user_text=effective_text,
            hostility_in=subsym_feats["hostility"],
            data_audit=data_audit,
            attention_window=window,
            params=self.params,
        )

        # 3. Janela de Pré-Processamento (t = t_req^-)
        pre_eval = self.pre_request.evaluate(
            user_text=user_text,
            attention_window=window,
            subsym_features=subsym_feats,
            data_audit=data_audit,
            params=self.params,
            record_if_fired=(not bypass_pre_call and pre_call_resolution is None),
        )
        
        # Phase 1: Track fatigue history
        current_fatigue = self.pre_request.current_fatigue(self.params)
        self._fatigue_history.append({
            "timestamp": time.time(),
            "fatigue": current_fatigue,
            "omega": pre_eval.omega,
            "threshold": pre_eval.threshold,
            "should_call": pre_eval.should_call,
            "turn_id": turn_id,
        })
        if len(self._fatigue_history) > self._fatigue_history_max:
            self._fatigue_history = self._fatigue_history[-self._fatigue_history_max:]
        if pre_eval.should_call and pre_call_resolution is None and not bypass_pre_call:
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.audit_log.append(
                "pre_call_triggered",
                {"turn_id": turn_id, "omega": pre_eval.omega, "call_type": pre_eval.pre_call.call_type.value if pre_eval.pre_call else None},
            )
            return ChatResponse(
                session_id=session_id,
                turn_id=turn_id,
                reply=pre_eval.pre_call.message if pre_eval.pre_call else "Chamada prévia acionada.",
                role_mode=role_mode,
                pre_call=pre_eval,
                routing=RoutingDecision(
                    complexity_c=0.0,
                    threshold_api=self.params.theta_api,
                    target="pre_call_gate",
                    depth=0.0,
                    multihop=0.0,
                    local_uncertainty=0.0,
                    risk=pre_eval.risk,
                    reason="Execução pausada na janela t = t_req^- para calibração prévia Visão + Data.",
                ),
                allostasis=allostasis,
                reappraisal=reappraisal,
                attention_window=window,
                epistemic_warnings=data_audit["limits"],
                latency_ms=round(elapsed, 2),
            )

        # 4. Execução de ferramentas conforme papel ativo (Programador / Pesquisador / Autônomo)
        tool_events: List[Dict[str, Any]] = []
        pending_approvals: List[PendingApproval] = []
        
        # Build active learning queue for all roles (used for autonomous web search trigger)
        all_neurons = await self.store.list_neurons(include_invalidated=False)
        all_synapses = await self.store.list_synapses()
        al_queue = self.lifelong.build_active_learning_queue(all_neurons, all_synapses, limit=5)
        
        # Auto-trigger web search for high-priority active learning items when network allows
        web_search_triggered = False
        if (self.governance.network_mode != NetworkMode.OFFLINE_STRICT and al_queue):
            top_item = al_queue[0]
            if top_item.get("priority", 0) >= 0.6:
                # High priority gap detected - trigger web search
                web_res = await self.web_tools.search(top_item.get("suggested_query", user_text), max_results=3)
                tool_events.append({"tool": "web_tools.search", "trigger": "active_learning", "item": top_item, "result": web_res})
                web_search_triggered = True
        
        if role_mode == AgentRole.PROGRAMMER:
            files = self.programmer.list_files(".", max_entries=30)
            tool_events.append({"tool": "programmer.list_files", "count": len(files), "sample": files[:12]})
        elif role_mode == AgentRole.RESEARCHER:
            if not web_search_triggered:
                web_res = await self.web_tools.search(user_text, max_results=3)
                tool_events.append({"tool": "web_tools.search", "result": web_res})
        elif role_mode == AgentRole.AUTONOMOUS:
            servers = self.mcp_hub.list_servers()
            tool_events.append({"tool": "autonomous.context", "mcp_servers": servers, "active_learning_top": al_queue})

        pending_approvals.extend(self.governance.list_pending())

        # 5. Roteamento Híbrido C(t) (Ollama Local vs Gemini API)
        routing = self.router.evaluate_routing(
            user_text=effective_text,
            role_mode=role_mode,
            attention_window=window,
            pre_eval=pre_eval,
            network_mode=self.governance.network_mode,
            gemini_available=self.gemini.is_configured,
            params=self.params,
        )

        system_prompt = self.personality.build_system_prompt(
            role_mode=role_mode.value,
            allostasis=allostasis,
            reappraisal=reappraisal,
            attention_window=window,
            params=self.params,
        )
        history = self._session_history.setdefault(session_id, [])
        tool_summary = f"\n[Ferramentas executadas]: {tool_events}" if tool_events else ""
        messages = [*history[-6:], {"role": "user", "content": effective_text + tool_summary}]

        gen_res = None
        if routing.target == "gemini_api":
            sanitized_ctx, _ = self.router.sanitize_context_for_api(effective_text, window)
            gen_res = await self.gemini.generate(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": sanitized_ctx}],
                temperature=allostasis.t_gen,
            )
            if not gen_res.ok:
                routing.reason += f" (Falha Gemini: {gen_res.error}; fallback para Ollama local)"
                routing.target = "ollama_local"

        if routing.target == "ollama_local":
            gen_res = await self.ollama.generate(
                system_prompt=system_prompt,
                messages=messages,
                temperature=allostasis.t_gen,
            )

        if gen_res is not None and gen_res.ok:
            draft_reply = gen_res.text
        else:
            routing.target = "deterministic_fallback"
            ollama_err = gen_res.error if gen_res else "Provedor indisponível"
            draft_reply = self._build_grounded_fallback_reply(
                user_text=effective_text,
                role_mode=role_mode,
                window=window,
                data_audit=data_audit,
                reappraisal=reappraisal,
                routing=routing,
                tool_events=tool_events,
                provider_note=ollama_err,
            )

        final_reply, safety_warnings = self.personality.audit_response_safety(draft_reply, reappraisal)
        all_warnings = [*data_audit["limits"], *safety_warnings]

        # 6. Registra síntese combinatória (HIPOTESE estrita com rho_synth), episódio e cache L1
        for cand in window.synthesis_candidates[:1]:
            parent_a = await self.store.get_neuron(str(cand["parent_a_id"]))
            parent_b = await self.store.get_neuron(str(cand["parent_b_id"]))
            if parent_a and parent_b:
                eps_new = round(self.params.rho_synth * min(parent_a.confidence, parent_b.confidence), 6)
                hyp_neuron = Neuron(
                    content=str(cand["proposed_content"]),
                    epistemic_type=EpistemicType.HIPOTESE,
                    confidence=eps_new,
                    relevance=0.62,
                    weight=0.48,
                    activation=0.42,
                    decay_rate=DEFAULT_DECAY_BY_TYPE[EpistemicType.HIPOTESE],
                    source_type="bissociation",
                    source_ref=f"{parent_a.id}+{parent_b.id}",
                    generator_model=routing.target,
                )
                vec_h = self.embedder.embed(hyp_neuron.content)
                await self.store.upsert_neuron(hyp_neuron, vec_h)
                self.vector_index.upsert(hyp_neuron.id, vec_h)
                await self.store.add_lineage(LineageEdge(child_id=hyp_neuron.id, parent_id=parent_a.id, derivation_rule="bissociation"))
                await self.store.add_lineage(LineageEdge(child_id=hyp_neuron.id, parent_id=parent_b.id, derivation_rule="bissociation"))

        ep_event = EpisodicEvent(
            content=user_text,
            role=role_mode.value,
            hostility_score=subsym_feats["hostility"],
            surprise_s=float(icm_metrics["surprise_s"]),
            urgency_u=subsym_feats["urgency"],
            impact_i=subsym_feats["impact"],
            noise_r=float(icm_metrics["noise_r"]),
        )
        await self.store.add_episodic_event(ep_event)

        used_ids = [it.neuron.id for it in window.items]
        self._turn_neurons[turn_id] = used_ids
        if used_ids and not window.active_conflicts and role_mode == AgentRole.ASSISTANT:
            min_eps = min(it.neuron.confidence for it in window.items)
            self.l1_cache.put_exact(
                query=user_text,
                role_mode=role_mode.value,
                reply=final_reply,
                supporting_neuron_ids=used_ids,
                min_confidence=min_eps,
                tau_exact=self.params.tau_exact,
            )

        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": final_reply})
        if len(history) > 20:
            del history[:-20]

        self.audit_log.append(
            "chat_turn",
            {
                "turn_id": turn_id,
                "role_mode": role_mode.value,
                "routing_target": routing.target,
                "complexity_c": routing.complexity_c,
                "omega": pre_eval.omega,
                "allostasis": allostasis.model_dump(),
                "icm": icm_metrics,
                "active_neuron_ids": used_ids,
            },
        )

        elapsed = (time.perf_counter() - t0) * 1000.0
        return ChatResponse(
            session_id=session_id,
            turn_id=turn_id,
            reply=final_reply,
            role_mode=role_mode,
            pre_call=pre_eval,
            routing=routing,
            allostasis=allostasis,
            reappraisal=reappraisal,
            attention_window=window,
            tool_events=tool_events,
            pending_approvals=pending_approvals,
            epistemic_warnings=all_warnings,
            latency_ms=round(elapsed, 2),
        )

    def _build_grounded_fallback_reply(
        self,
        user_text: str,
        role_mode: AgentRole,
        window: AttentionWindow,
        data_audit: Dict[str, Any],
        reappraisal: Any,
        routing: RoutingDecision,
        tool_events: List[Dict[str, Any]],
        provider_note: str | None,
    ) -> str:
        top_mem_txt = "\n".join(
            f"- [{it.neuron.epistemic_type.value} | ε={it.neuron.confidence:.2f} | P={it.selection_score:.2f}] {it.neuron.content}"
            for it in window.items[:4]
        ) or "- Nenhuma memória com ativação acima do limiar nesta consulta."

        return (
            f"**[Modo Cognitivo Determinístico — Ollama/Gemini inativo ou offline]**\n\n"
            f"- **Objetivo funcional (Reavaliação Visão)**: {reappraisal.functional_intent}\n"
            f"- **Papel**: `{role_mode.value}` | **Roteamento C(t)**: `{routing.complexity_c:.2f}` (limiar `{routing.threshold_api:.2f}`)\n"
            f"- **Memórias ativadas em A_t**:\n{top_mem_txt}\n"
            + (f"- **Ferramentas**: {tool_events}\n" if tool_events else "")
            + f"- **Nota técnica do provedor**: `{provider_note}` — inicie o Ollama (`ollama serve`) ou configure `GEMINI_API_KEY` para geração neural completa."
        )

    async def apply_feedback(
        self,
        turn_id: Optional[str],
        neuron_ids: Optional[List[str]],
        utility_u: float,
        note: str = "",
    ) -> Dict[str, Any]:
        target_ids = neuron_ids or (self._turn_neurons.get(turn_id or "", []) if turn_id else [])
        neurons = await self.store.list_neurons(include_invalidated=False)
        synapses = await self.store.list_synapses()
        upd_n, upd_s = apply_hebbian_reconsolidation(neurons, synapses, target_ids, utility_u, self.params)

        if upd_n:
            await self.store.update_neurons_bulk(upd_n)
        for s in upd_s:
            await self.store.upsert_synapse(s)

        if self._last_feature_vec is not None:
            adj = np.clip(
                np.full((1, 5), 0.5 + 0.3 * utility_u, dtype=np.float32),
                0.05,
                0.95,
            )
            self.subsym.adapt_from_feedback(self._last_feature_vec, adj)

        await self.store.log_feedback(turn_id, target_ids, utility_u, note)
        self.audit_log.append("hebbian_feedback", {"turn_id": turn_id, "neuron_ids": target_ids, "utility_u": utility_u})
        return {"updated_neurons": len(upd_n), "updated_synapses": len(upd_s), "neuron_ids": target_ids}

    async def add_manual_neuron(
        self,
        content: str,
        epistemic_type: EpistemicType,
        confidence: float,
        source_type: str = "human_input",
        parent_ids: Optional[List[str]] = None,
    ) -> Neuron:
        # Invariante H3: sínteses ou hipóteses respeitam teto de confiança
        capped_conf = float(max(0.0, min(1.0, confidence)))
        if parent_ids:
            parents = [await self.store.get_neuron(pid) for pid in parent_ids]
            valid_parents = [p for p in parents if p is not None]
            if valid_parents:
                max_allowed = self.params.rho_prop * min(p.confidence for p in valid_parents)
                capped_conf = min(capped_conf, max_allowed)

        neuron = Neuron(
            content=content,
            epistemic_type=epistemic_type,
            confidence=round(capped_conf, 4),
            relevance=0.75,
            weight=0.65,
            activation=0.50,
            decay_rate=DEFAULT_DECAY_BY_TYPE[epistemic_type],
            source_type=source_type,
            source_ref="dashboard_hitl",
            generator_model="human",
        )
        vec = self.embedder.embed(neuron.content)
        await self.store.upsert_neuron(neuron, vec)
        self.vector_index.upsert(neuron.id, vec)
        for pid in parent_ids or []:
            await self.store.add_lineage(LineageEdge(child_id=neuron.id, parent_id=pid, derivation_rule="manual_lineage"))
            await self.store.upsert_synapse(Synapse(source_id=pid, target_id=neuron.id, weight_e=0.55))
        self.vector_index.persist()
        self.audit_log.append("neuron_added", {"id": neuron.id, "type": epistemic_type.value, "confidence": neuron.confidence})
        return neuron

    # Phase 1: Fatigue history endpoint
    def get_fatigue_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retorna histórico de fadiga F(t) para visualização no Radar."""
        return self._fatigue_history[-limit:]

    def get_fatigue_trend(self) -> Dict[str, Any]:
        """Calcula tendência da fadiga: 'increasing', 'decreasing', 'stable'."""
        if len(self._fatigue_history) < 2:
            return {"trend": "stable", "slope": 0.0}
        
        recent = self._fatigue_history[-10:]
        if len(recent) < 2:
            return {"trend": "stable", "slope": 0.0}
        
        # Simple linear regression slope
        n = len(recent)
        x_vals = list(range(n))
        y_vals = [r["fatigue"] for r in recent]
        
        x_mean = sum(x_vals) / n
        y_mean = sum(y_vals) / n
        
        numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
        denominator = sum((x - x_mean) ** 2 for x in x_vals)
        
        slope = numerator / denominator if denominator != 0 else 0.0
        
        if slope > 0.01:
            trend = "increasing"
        elif slope < -0.01:
            trend = "decreasing"
        else:
            trend = "stable"
        
        return {
            "trend": trend,
            "slope": round(slope, 4),
            "current_fatigue": y_vals[-1],
            "avg_fatigue": round(sum(y_vals) / n, 4)
        }

    # Phase 2: Emotional state calculation
    def _calculate_emotional_state(self, hostility: float, fatigue: float, engagement: float, calm: float) -> str:
        """Calcula estado emocional baseado em H(t), F(t), engajamento e calma."""
        # ANGRY: H(t) ≥ 0.50 OR ω(t) ≥ 0.88 (critical override)
        if hostility >= 0.50:
            return "furioso"
        
        # TIRED: F(t) > 0.7
        if fatigue > 0.7:
            return "cansado"
        
        # ANNOYED: 0.25 ≤ H(t) < 0.50
        if hostility >= 0.25:
            return "chateado"
        
        # HAPPY: H(t) < 0.25 AND F(t) < 0.3 AND engagement > 0.6
        if hostility < 0.25 and fatigue < 0.3 and engagement > 0.6:
            return "feliz"
        
        # NEUTRAL: default
        return "neutro"
    
    # Phase 2: Interest profile tracking
    def _extract_topics(self, text: str) -> List[str]:
        """Extrai tópicos principais do texto (simplificado)."""
        # Simple keyword extraction - can be enhanced with NER later
        tech_keywords = [
            "python", "javascript", "typescript", "react", "vue", "angular", "node",
            "api", "rest", "graphql", "database", "sql", "nosql", "mongodb", "postgres",
            "docker", "kubernetes", "aws", "azure", "gcp", "cloud", "devops",
            "machine learning", "ml", "ai", "llm", "transformers", "huggingface",
            "fastapi", "flask", "django", "express", "nextjs", "nuxt",
            "git", "github", "ci/cd", "pipeline", "test", "testing",
            "architecture", "microservices", "monolith", "clean code", "design patterns",
            "async", "await", "concurrency", "threading", "multiprocessing",
            "vector", "embedding", "hnsw", "faiss", "rag", "retrieval",
            "ollama", "gemini", "openai", "anthropic", "llama", "qwen"
        ]
        
        topics = []
        text_lower = text.lower()
        for kw in tech_keywords:
            if kw in text_lower:
                topics.append(kw)
        
        # Also extract capitalized words (potential proper nouns/technologies)
        import re
        caps = re.findall(r'\b[A-Z][a-zA-Z]+(?:\.[a-zA-Z]+)*\b', text)
        for cap in caps[:5]:  # Limit to 5
            if len(cap) > 2:
                topics.append(cap.lower())
        
        return list(set(topics))[:10]  # Max 10 topics
    
    def _update_interest_profile(self, topics: List[str], engagement: float, curiosity: float):
        """Atualiza perfil de interesses baseado nos tópicos da interação."""
        now = time.time()
        
        for topic in topics:
            # Increment interest weight
            current = self._interest_profile.get(topic, 0.1)
            # Boost based on engagement and curiosity
            boost = 0.05 * (1 + engagement + curiosity)
            new_weight = min(1.0, current + boost)
            self._interest_profile[topic] = new_weight
            self._topic_affinity[topic] = new_weight
            
            # Track curiosity
            if curiosity > 0.6:
                if topic not in self._curiosity_history:
                    self._curiosity_history.append(topic)
                    if len(self._curiosity_history) > 50:
                        self._curiosity_history = self._curiosity_history[-50:]
        
        # Decay old topics not seen in last 10 interactions
        self._last_interaction_topics = topics
        for topic in list(self._interest_profile.keys()):
            if topic not in self._last_interaction_topics:
                # Slow decay
                self._interest_profile[topic] *= 0.98
                if self._interest_profile[topic] < 0.1:
                    del self._interest_profile[topic]
        
        # Keep top 20 interests
        if len(self._interest_profile) > 20:
            sorted_interests = sorted(self._interest_profile.items(), key=lambda x: x[1], reverse=True)
            self._interest_profile = dict(sorted_interests[:20])
    
    def get_interest_profile(self) -> Dict[str, Any]:
        """Retorna perfil de interesses para visualização."""
        return {
            "interests": dict(sorted(self._interest_profile.items(), key=lambda x: x[1], reverse=True)),
            "curiosity_history": self._curiosity_history[-20:],
            "topic_affinity": self._topic_affinity
        }
    
    def get_emotional_state(self) -> Dict[str, Any]:
        """Retorna estado emocional atual com detalhes."""
        return {
            "state": self._current_emotional_state,
            "interests": self.get_interest_profile()
        }
    
    # Phase 3: Learning propagation
    async def _propagate_learning(self, source_neuron_id: str, target_neuron_ids: List[str], feedback: str, utility: float):
        """Propaga aprendizado para sinapses baseado em feedback positivo/negativo."""
        if not target_neuron_ids:
            return
        
        source_neuron = await self.store.get_neuron(source_neuron_id)
        if not source_neuron:
            return
        
        positive_feedback = utility > 0.3
        negative_feedback = utility < -0.3
        
        for target_id in target_neuron_ids[:8]:  # Limit to 8 targets
            target_neuron = await self.store.get_neuron(target_id)
            if not target_neuron:
                continue
            
            # Get existing synapse
            synapses = await self.store.list_synapses()
            existing = next((s for s in synapses if s.source_id == source_neuron_id and s.target_id == target_id), None)
            
            if existing:
                weight = existing.weight_e
                if positive_feedback:
                    # Hebbian strengthening with feedback multiplier
                    delta = self.params.eta_syn * utility * 0.5
                    weight = min(self.params.w_max, weight + delta)
                elif negative_feedback:
                    # Inhibitory with feedback
                    delta = self.params.eta_syn * abs(utility) * 0.3
                    weight = max(self.params.w_min, weight - delta)
                
                # Update synapse
                from jarda.cognitive.models import Synapse
                updated = Synapse(
                    source_id=source_neuron_id,
                    target_id=target_id,
                    weight_e=round(weight, 4),
                    updated_at=time.time()
                )
                await self.store.upsert_synapse(updated)
        
        self.vector_index.persist()
        self.audit_log.append("learning_propagation", {
            "source": source_neuron_id,
            "targets": target_neuron_ids[:8],
            "utility": utility,
            "feedback_type": "positive" if positive_feedback else ("negative" if negative_feedback else "neutral")
        })
    
    # Phase 3: Contextual memory evolution - auto-create PREFERENCIA neurons
    async def _evolve_contextual_memory(self, topics: List[str], engagement: float):
        """Cria neurônios PREFERENCIA quando tópico aparece 3+ vezes."""
        topic_counts = {}
        
        # Count topic occurrences in recent autonomous findings
        for topic in topics:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
            
            # If topic appeared 3+ times with good engagement, create PREFERENCIA
            if topic_counts[topic] >= 3 and engagement > 0.5:
                pref_id = f"pref_{topic.replace(' ', '_').replace('.', '_')}"
                
                # Check if already exists
                existing = await self.store.get_neuron(pref_id)
                if not existing:
                    neuron = await self.store_autonomous_finding(
                        content=f"Preferência detectada: interesse recorrente em {topic}",
                        source="contextual_memory_evolution",
                        confidence=0.75,
                        epistemic_type=EpistemicType.PREFERENCIA,
                    )
                    # Link to related neurons
                    related = await self.store.list_neurons(include_invalidated=False)
                    for n in related:
                        if topic.lower() in n.content.lower() and n.id != neuron.id:
                            await self.store.upsert_synapse(Synapse(
                                source_id=neuron.id,
                                target_id=n.id,
                                weight_e=0.6,
                                updated_at=time.time()
                            ))
                    self.audit_log.append("preference_created", {
                        "topic": topic,
                        "neuron_id": neuron.id,
                        "count": topic_counts[topic]
                    })
