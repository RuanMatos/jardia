export type EpistemicType = 'FATO' | 'REGRA' | 'EPISODIO' | 'HIPOTESE' | 'PREFERENCIA';
export type NeuronStatus = 'ACTIVE' | 'NEEDS_REVIEW' | 'INVALIDATED' | 'PRUNED';
export type NetworkMode = 'OFFLINE_STRICT' | 'ON_DEMAND_APPROVAL' | 'ASSISTED_CONTINUOUS';
export type AgentRole = 'assistant' | 'programmer' | 'researcher' | 'autonomous';

export interface Neuron {
  id: string;
  content: string;
  epistemic_type: EpistemicType;
  confidence: number;
  relevance: number;
  weight: number;
  activation: number;
  decay_rate: number;
  last_activated_at: number;
  status: NeuronStatus;
  source_type: string;
  source_ref: string;
  generator_model: string;
  created_at: number;
}

export interface Synapse {
  source_id: string;
  target_id: string;
  weight_e: number;
  updated_at: number;
}

export interface LineageEdge {
  child_id: string;
  parent_id: string;
  derivation_rule: string;
  created_at: number;
}

export interface AttentionItem {
  neuron: Neuron;
  selection_score: number;
  semantic_sim: number;
  conflict_penalty: number;
}

export interface AttentionWindow {
  items: AttentionItem[];
  active_conflicts: Array<{
    source_id: string;
    target_id: string;
    weight_e: number;
    source_preview: string;
    target_preview: string;
  }>;
  synthesis_candidates: Array<Record<string, unknown>>;
}

export interface PreCallMessage {
  call_type: string;
  title: string;
  message: string;
  options: string[];
  referenced_neuron_ids: string[];
}

export interface PreCallEvaluation {
  should_call: boolean;
  omega: number;
  threshold: number;
  risk: number;
  ambiguity: number;
  opportunity: number;
  conflict: number;
  fatigue: number;
  critical_override: boolean;
  tau_risk?: number;
  tau_amb?: number;
  tau_opp?: number;
  pre_call: PreCallMessage | null;
}

export interface AllostaticState {
  calm: number;
  engagement: number;
  rigor: number;
  hostility_in: number;
  t_gen: number;
}

export interface CognitiveReappraisal {
  raw_hostility: number;
  functional_intent: string;
  deescalation_strategy: string;
  anti_sycophancy_triggered: boolean;
  data_epistemic_limits: string[];
}

export interface RoutingDecision {
  complexity_c: number;
  threshold_api: number;
  target: string;
  depth: number;
  multihop: number;
  local_uncertainty: number;
  risk: number;
  sanitized_payload_preview?: string | null;
  reason: string;
}

export interface PendingApproval {
  id: string;
  category: string;
  reversibility: string;
  description: string;
  payload: Record<string, unknown>;
  created_at: number;
  status: string;
}

export interface ChatResponse {
  session_id: string;
  turn_id: string;
  reply: string;
  role_mode: AgentRole;
  pre_call: PreCallEvaluation;
  routing: RoutingDecision;
  allostasis: AllostaticState;
  reappraisal: CognitiveReappraisal;
  attention_window: AttentionWindow;
  tool_events: Array<Record<string, unknown>>;
  pending_approvals: PendingApproval[];
  epistemic_warnings: string[];
  latency_ms: number;
}

export interface GovernanceStatus {
  network_mode: NetworkMode;
  kill_switch_active: boolean;
  ollama: { available: boolean; configured_model: string; installed_models: string[]; configured_model_ready: boolean; error?: string };
  gemini: { available: boolean; model: string; sdk_installed: boolean; key_present: boolean };
  embedder_mode: string;
  vector_index: { backend: string; count: number };
  l1_cache: { entries: number; hot_activations: number; hits: number; misses: number; hit_rate: number; invalidations: number };
  fatigue: number;
  total_pre_calls: number;
  pending_episodic_count: number;
  active_learning_queue: Array<{
    neuron_id: string;
    content: string;
    epistemic_type: string;
    confidence: number;
    status: string;
    in_conflict: boolean;
    priority: number;
    suggested_query: string;
  }>;
  icm_surprise_history: number[];
  domain_acl: { allowed: string[]; blocked: string[] };
  pending_approvals: PendingApproval[];
  mcp_servers: Array<{ name: string; enabled: boolean; transport: string; description: string; command?: string; url?: string }>;
  recent_audit: Array<{ ts: number; event_type: string; payload: Record<string, unknown> }>;
  params: Record<string, unknown>;
}
