import type { AgentRole, AttentionWindow, ChatResponse, EpistemicType, GovernanceStatus, LineageEdge, NetworkMode, Neuron, Synapse } from './types';

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`${resp.status}: ${txt}`);
  }
  return (await resp.json()) as T;
}

export const jardaApi = {
  getStatus: () => apiJson<GovernanceStatus>('/api/governance/status'),
  sendChat: (payload: {
    session_id?: string;
    message: string;
    role_mode: AgentRole;
    pre_call_resolution?: string;
    bypass_pre_call?: boolean;
  }) => apiJson<ChatResponse>('/api/chat', { method: 'POST', body: JSON.stringify(payload) }),
  sendFeedback: (payload: { turn_id?: string; neuron_ids?: string[]; utility_u: number; note?: string }) =>
    apiJson<{ updated_neurons: number; updated_synapses: number }>('/api/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  resetFatigue: () => apiJson<{ fatigue: number }>('/api/chat/reset-fatigue', { method: 'POST' }),

  getGraph: () =>
    apiJson<{
      neurons: Neuron[];
      synapses: Synapse[];
      lineage: LineageEdge[];
      hot_activations: Record<string, number>;
      attention_window?: AttentionWindow;
      network_mode?: NetworkMode;
    }>('/api/graph'),
  addNeuron: (payload: { content: string; epistemic_type: EpistemicType; confidence: number; parent_ids?: string[] }) =>
    apiJson<Neuron>('/api/neurons', { method: 'POST', body: JSON.stringify(payload) }),
  getLineage: (id: string) =>
    apiJson<{ neuron: Neuron; ancestors: Array<Record<string, unknown>>; descendants: Array<Record<string, unknown>> }>(
      `/api/neurons/${id}/lineage`,
    ),
  promoteNeuron: (id: string, new_confidence = 0.92) =>
    apiJson<Neuron>(`/api/neurons/${id}/promote`, { method: 'POST', body: JSON.stringify({ new_confidence }) }),
  invalidateNeuron: (id: string, invalidate_completely = true, new_confidence?: number) =>
    apiJson<{ root_id: string; affected_neuron_ids: string[]; affected_count: number; l1_entries_invalidated: number }>(
      `/api/neurons/${id}/invalidate`,
      { method: 'POST', body: JSON.stringify({ invalidate_completely, new_confidence }) },
    ),
  upsertSynapse: (source_id: string, target_id: string, weight_e: number) =>
    apiJson<Synapse>('/api/synapses', { method: 'POST', body: JSON.stringify({ source_id, target_id, weight_e }) }),
  deleteSynapse: (source_id: string, target_id: string) =>
    apiJson<{ pruned: boolean }>(
      `/api/synapses?source_id=${encodeURIComponent(source_id)}&target_id=${encodeURIComponent(target_id)}`,
      { method: 'DELETE' },
    ),

  setNetworkMode: (mode: NetworkMode) =>
    apiJson<{ network_mode: NetworkMode }>('/api/governance/network-mode', { method: 'POST', body: JSON.stringify({ mode }) }),
  setDomainAcl: (domain: string, policy: 'ALLOW' | 'BLOCK') =>
    apiJson<{ allowed: string[]; blocked: string[] }>('/api/governance/domain-acl', {
      method: 'POST',
      body: JSON.stringify({ domain, policy }),
    }),
  setKillSwitch: (active: boolean) =>
    apiJson<{ kill_switch_active: boolean }>('/api/governance/kill-switch', {
      method: 'POST',
      body: JSON.stringify({ active }),
    }),
  setOllamaModel: (model: string) =>
    apiJson<{ configured_model: string; ollama: Record<string, unknown> }>('/api/governance/ollama-model', {
      method: 'POST',
      body: JSON.stringify({ model }),
    }),
  consolidate: () => apiJson<Record<string, number>>('/api/governance/consolidate', { method: 'POST' }),
  exportSnapshot: () => apiJson<{ exported: boolean; path: string; neuron_count: number }>('/api/governance/snapshot', { method: 'POST' }),
  decideApproval: (id: string, approved: boolean) =>
    apiJson<{
      approval: Record<string, unknown>;
      execution: {
        executed?: boolean;
        ok?: boolean;
        items?: Array<{ title: string; url: string; untrusted_excerpt: string }>;
        error?: string;
        reason?: string;
      };
    }>(`/api/governance/approvals/${id}`, {
      method: 'POST',
      body: JSON.stringify({ approved }),
    }),
  webSearch: (query: string, max_results = 5, approved_override = false) =>
    apiJson<{
      ok: boolean;
      queued?: boolean;
      blocked?: boolean;
      reason?: string;
      error?: string;
      items?: Array<{ title: string; url: string; untrusted_excerpt: string }>;
      warnings?: string[];
      approval?: { id: string; description: string; payload: Record<string, unknown> };
    }>('/api/governance/web-search', {
      method: 'POST',
      body: JSON.stringify({ query, max_results, approved_override }),
    }),
  upsertMcpConnector: (name: string, spec: Record<string, unknown>) =>
    apiJson<Record<string, unknown>>('/api/mcp/connectors', { method: 'POST', body: JSON.stringify({ name, spec }) }),
  discoverMcpTools: (name: string) =>
    apiJson<{ ok: boolean; tools?: Array<{ name: string; description: string }>; error?: string }>(
      `/api/mcp/connectors/${encodeURIComponent(name)}/discover`,
      { method: 'POST' },
    ),

  runLabSuite: () => apiJson<Record<string, unknown>>('/api/lab/run-suite', { method: 'POST' }),
  getLabResults: () => apiJson<Record<string, unknown>>('/api/lab/results'),

  // Phase 1: Fatigue history
  getFatigueHistory: (limit: number = 50) => apiJson<{
    history: Array<{
      timestamp: number;
      fatigue: number;
      omega: number;
      threshold: number;
      should_call: boolean;
      turn_id: string;
    }>;
    trend: {
      trend: 'increasing' | 'decreasing' | 'stable';
      slope: number;
      current_fatigue: number;
      avg_fatigue: number;
    };
    count: number;
  }>(`/api/governance/fatigue-history?limit=${limit}`),

  // Phase 2: Personality & Interests
  getPersonality: () => apiJson<{
    state: string;
    interests: {
      interests: Record<string, number>;
      curiosity_history: string[];
      topic_affinity: Record<string, number>;
    };
  }>('/api/lab/personality'),
  
  getInterests: () => apiJson<{
    interests: Record<string, number>;
    curiosity_history: string[];
    topic_affinity: Record<string, number>;
  }>('/api/lab/interests'),

  // Phase 3: Learning Graph
  getLearningGraph: () => apiJson<{
    neurons: Array<{
      id: string;
      type: string;
      valence: number;
      activation: number;
      weight: number;
      connections: number;
    }>;
    synapses: Array<{
      source: string;
      target: string;
      weight: number;
      type: string;
      utility: number;
      updates: number;
    }>;
    stats: {
      total_neurons: number;
      total_synapses: number;
      avg_weight: number;
      max_weight: number;
      learning_events: number;
    };
  }>('/api/lab/learning-graph'),

  triggerLearning: (sourceId: string, targetIds: string[], feedback: string, utility: number) => 
    apiJson<{ ok: boolean }>('/api/lab/trigger-learning', {
      method: 'POST',
      body: JSON.stringify({ source_id: sourceId, target_ids: targetIds, feedback, utility })
    }),

  // Autonomia
  getAutonomyStatus: () => apiJson<{
    running: boolean;
    enabled: boolean;
    cycle_interval: number;
    max_actions_per_cycle: number;
    min_priority_threshold: number;
    web_search_auto_approve: boolean;
    recent_activity_count: number;
    last_activity: {
      timestamp: number;
      cycle_action: number;
      action: string;
      query?: string;
      neuron_id?: string;
      result: string;
      created_neurons?: string[];
      items_found?: number;
    } | null;
  }>('/api/autonomy/status'),
  startAutonomy: (enabled: boolean) => apiJson<{
    started: boolean;
    stopped: boolean;
    status: {
      running: boolean;
      enabled: boolean;
      cycle_interval: number;
      max_actions_per_cycle: number;
      min_priority_threshold: number;
      web_search_auto_approve: boolean;
      recent_activity_count: number;
      last_activity: any;
    };
  }>('/api/autonomy/start', { method: 'POST', body: JSON.stringify({ enabled }) }),
  stopAutonomy: () => apiJson<{
    stopped: boolean;
    status: {
      running: boolean;
      enabled: boolean;
      cycle_interval: number;
      max_actions_per_cycle: number;
      min_priority_threshold: number;
      web_search_auto_approve: boolean;
      recent_activity_count: number;
      last_activity: any;
    };
  }>('/api/autonomy/stop', { method: 'POST' }),
  getAutonomyActivity: (limit: number = 50) => apiJson<{
    activity: Array<{
      timestamp: number;
      cycle_action: number;
      action: string;
      query?: string;
      neuron_id?: string;
      result: string;
      created_neurons?: string[];
      items_found?: number;
    }>;
  }>(`/api/autonomy/activity?limit=${limit}`),
  setAutonomyGoal: (payload: { goal: string; priority: number }) =>
    apiJson<{ goal_set: boolean; neuron_id: string; goal: string }>('/api/autonomy/goal', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  autonomyFeedback: (payload: { action_timestamp: number; utility: number; note?: string }) =>
    apiJson<{ feedback_applied: boolean; updated_neurons: number; neuron_ids: string[] }>('/api/autonomy/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
