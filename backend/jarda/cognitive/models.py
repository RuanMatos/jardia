"""Modelos estruturados de dados para Neurônio Digital, Visão, Data e Governança."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EpistemicType(str, Enum):
    """Classificação epistêmica governada por Data (Seção 2.1)."""

    FATO = "FATO"
    REGRA = "REGRA"
    EPISODIO = "EPISODIO"
    HIPOTESE = "HIPOTESE"
    PREFERENCIA = "PREFERENCIA"


DEFAULT_DECAY_BY_TYPE: Dict[EpistemicType, float] = {
    EpistemicType.FATO: 0.02,
    EpistemicType.REGRA: 0.01,
    EpistemicType.PREFERENCIA: 0.03,
    EpistemicType.HIPOTESE: 0.12,
    EpistemicType.EPISODIO: 0.18,
}


class NeuronStatus(str, Enum):
    ACTIVE = "ACTIVE"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    INVALIDATED = "INVALIDATED"
    PRUNED = "PRUNED"


class NetworkMode(str, Enum):
    OFFLINE_STRICT = "OFFLINE_STRICT"
    ON_DEMAND_APPROVAL = "ON_DEMAND_APPROVAL"
    ASSISTED_CONTINUOUS = "ASSISTED_CONTINUOUS"


class AgentRole(str, Enum):
    ASSISTANT = "assistant"
    PROGRAMMER = "programmer"
    RESEARCHER = "researcher"
    AUTONOMOUS = "autonomous"


class PreCallType(str, Enum):
    RISK_ALERT = "RISK_ALERT"
    INTENT_CALIBRATION = "INTENT_CALIBRATION"
    ASSOCIATIVE_RESCUE = "ASSOCIATIVE_RESCUE"
    PREMISE_CHECK = "PREMISE_CHECK"


class ReversibilityLevel(str, Enum):
    READ_ONLY = "READ_ONLY"
    REVERSIBLE_LOCAL = "REVERSIBLE_LOCAL"
    IRREVERSIBLE_OR_EXTERNAL = "IRREVERSIBLE_OR_EXTERNAL"


class Neuron(BaseModel):
    """Tupla estrutural n_i = (c_i, tau_i, eps_i, r_i, w_i, a_i, gamma_i, t_last) + proveniência."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    content: str
    valence: float = 0.0  # r_i - valência emocional [-1, 1]
    epistemic_type: EpistemicType = EpistemicType.HIPOTESE
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)  # ε_i
    relevance: float = Field(default=0.5, ge=0.0, le=1.0)  # r_i
    weight: float = Field(default=0.5, ge=0.0, le=1.0)  # w_i
    activation: float = Field(default=0.0, ge=0.0, le=1.0)  # a_i
    decay_rate: float = Field(default=0.05, ge=0.0, le=1.0)  # γ_i
    last_activated_at: float = Field(default_factory=time.time)
    status: NeuronStatus = NeuronStatus.ACTIVE
    source_type: str = "user_input"
    source_ref: str = "session"
    generator_model: str = "local"
    created_at: float = Field(default_factory=time.time)


class Synapse(BaseModel):
    """Aresta direcionada ponderada e sinalizada e_ji em [-1, 1]."""

    source_id: str  # n_j
    target_id: str  # n_i
    weight_e: float = Field(ge=-1.0, le=1.0)
    type_e: str = "excitatory"  # "excitatory" | "inhibitory" | "association" | "preference"
    utility: float = 0.0  # u_t feedback value
    updates: int = 1  # número de atualizações de aprendizado
    updated_at: float = Field(default_factory=time.time)


class LineageEdge(BaseModel):
    """Rastreabilidade de proveniência para conter contágio epistêmico (Seção 9.3)."""

    child_id: str
    parent_id: str
    derivation_rule: str = "inference"
    created_at: float = Field(default_factory=time.time)


class AttentionItem(BaseModel):
    neuron: Neuron
    selection_score: float  # P_i(t)
    semantic_sim: float
    conflict_penalty: float


class AttentionWindow(BaseModel):
    items: List[AttentionItem] = Field(default_factory=list)
    active_conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    synthesis_candidates: List[Dict[str, Any]] = Field(default_factory=list)


class PreCallMessage(BaseModel):
    call_type: PreCallType
    title: str
    message: str
    options: List[str] = Field(default_factory=list)
    referenced_neuron_ids: List[str] = Field(default_factory=list)


class PreCallEvaluation(BaseModel):
    should_call: bool
    omega: float
    threshold: float
    risk: float
    ambiguity: float
    opportunity: float
    conflict: float
    fatigue: float
    critical_override: bool = False
    pre_call: Optional[PreCallMessage] = None


class AllostaticState(BaseModel):
    calm: float = Field(ge=0.0, le=1.0)
    engagement: float = Field(ge=0.0, le=1.0)
    rigor: float = Field(ge=0.0, le=1.0)
    hostility_in: float = Field(default=0.0, ge=0.0, le=1.0)
    t_gen: float = Field(default=0.65, ge=0.05, le=1.5)


class CognitiveReappraisal(BaseModel):
    raw_hostility: float
    functional_intent: str
    deescalation_strategy: str
    anti_sycophancy_triggered: bool = False
    data_epistemic_limits: List[str] = Field(default_factory=list)


class RoutingDecision(BaseModel):
    complexity_c: float
    threshold_api: float
    target: str  # "l1_cache" | "ollama_local" | "gemini_api" | "deterministic_fallback"
    depth: float
    multihop: float
    local_uncertainty: float
    risk: float
    sanitized_payload_preview: Optional[str] = None
    reason: str


class PendingApproval(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:10])
    category: str  # "command" | "file_edit" | "web_fetch" | "mcp_tool"
    reversibility: ReversibilityLevel
    description: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    status: str = "PENDING"  # PENDING | APPROVED | REJECTED


class EpisodicEvent(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    content: str
    role: str
    hostility_score: float = 0.0
    surprise_s: float = 0.5
    urgency_u: float = 0.3
    impact_i: float = 0.4
    noise_r: float = 0.2
    consolidated: bool = False
    created_at: float = Field(default_factory=time.time)


class ChatResponse(BaseModel):
    session_id: str
    turn_id: str
    reply: str
    role_mode: AgentRole
    pre_call: PreCallEvaluation
    routing: RoutingDecision
    allostasis: AllostaticState
    reappraisal: CognitiveReappraisal
    attention_window: AttentionWindow
    tool_events: List[Dict[str, Any]] = Field(default_factory=list)
    pending_approvals: List[PendingApproval] = Field(default_factory=list)
    epistemic_warnings: List[str] = Field(default_factory=list)
    latency_ms: float
