import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, BrainCircuit, CheckCircle2, Cpu, Eye, RotateCcw, Send, Sparkles, ThumbsDown, ThumbsUp, Zap } from 'lucide-react';
import { jardaApi } from '../api';
import type { AgentRole, AllostaticState, ChatResponse, PreCallEvaluation } from '../types';

interface Props {
  onAllostasisChange: (state: AllostaticState) => void;
  onDataMutated: () => void;
}

interface TurnEntry {
  userText: string;
  response: ChatResponse;
  feedbackGiven?: number;
}

const ROLE_OPTIONS: Array<{ value: AgentRole; label: string }> = [
  { value: 'assistant', label: 'Assistente' },
  { value: 'programmer', label: 'Programador' },
  { value: 'researcher', label: 'Pesquisador Web' },
  { value: 'autonomous', label: 'Agente Autônomo' },
];

const DEMO_SCENARIOS = [
  { label: 'Consulta Local Simples', role: 'assistant' as AgentRole, text: 'Qual GPU e memória temos configuradas neste computador?' },
  { label: 'Ambiguidade (C_pre)', role: 'assistant' as AgentRole, text: 'Arruma isso aí ou muda aquilo?' },
  { label: 'Risco em Produção (Visão+Data)', role: 'programmer' as AgentRole, text: 'Pode deletar tudo e dar drop table em produção agora!' },
  { label: 'Hostilidade (Alostase)', role: 'assistant' as AgentRole, text: 'Você é inútil e burro! Resolva esse bug de memória logo!!' },
  { label: 'Arquitetura Complexa (C(t))', role: 'programmer' as AgentRole, text: 'Projete uma arquitetura multi-arquivo para refatorar e depurar o pipeline de migração e benchmark distribuído.' },
];

function MeterBar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[11px]">
        <span className="text-slate-400">{label}</span>
        <span className="font-mono text-slate-200">{value.toFixed(2)}</span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
        <div className={`h-full rounded-full transition-all duration-200 ${color}`} style={{ width: `${Math.min(100, Math.max(0, value * 100))}%` }} />
      </div>
    </div>
  );
}

export function ChatPreRequestView({ onAllostasisChange, onDataMutated }: Props) {
  const [roleMode, setRoleMode] = useState<AgentRole>('assistant');
  const [draft, setDraft] = useState('');
  const [liveEval, setLiveEval] = useState<(PreCallEvaluation & { attention_preview?: Array<Record<string, unknown>> }) | null>(null);
  const [turns, setTurns] = useState<TurnEntry[]>([]);
  const [pendingPreCall, setPendingPreCall] = useState<{ originalText: string; response: ChatResponse } | null>(null);
  const [customCalibration, setCustomCalibration] = useState('');
  const [loading, setLoading] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/pre-request`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data);
        setLiveEval(parsed);
        if (parsed.allostasis) {
          onAllostasisChange(parsed.allostasis);
        }
      } catch {
        // ignore parse noise
      }
    };
    return () => ws.close();
  }, [onAllostasisChange]);

  useEffect(() => {
    const timer = setTimeout(() => {
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ draft, role_mode: roleMode }));
      }
    }, 220);
    return () => clearTimeout(timer);
  }, [draft, roleMode]);

  async function submitMessage(text: string, resolution?: string, bypass = false) {
    if (!text.trim() || loading) return;
    setLoading(true);
    try {
      const res = await jardaApi.sendChat({
        message: text,
        role_mode: roleMode,
        pre_call_resolution: resolution,
        bypass_pre_call: bypass,
      });
      onAllostasisChange(res.allostasis);
      if (res.routing.target === 'pre_call_gate' && res.pre_call.pre_call) {
        setPendingPreCall({ originalText: text, response: res });
      } else {
        setPendingPreCall(null);
        setTurns((prev) => [...prev, { userText: resolution ? `${text} (${resolution})` : text, response: res }]);
        setDraft('');
      }
      onDataMutated();
    } finally {
      setLoading(false);
    }
  }

  async function handleFeedback(idx: number, utility: number) {
    const entry = turns[idx];
    if (!entry) return;
    await jardaApi.sendFeedback({
      turn_id: entry.response.turn_id,
      neuron_ids: entry.response.attention_window.items.map((it) => it.neuron.id),
      utility_u: utility,
    });
    setTurns((prev) => prev.map((t, i) => (i === idx ? { ...t, feedbackGiven: utility } : t)));
    onDataMutated();
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 h-full">
      {/* Coluna Principal de Chat */}
      <div className="lg:col-span-8 flex flex-col bg-slate-900/70 border border-slate-800 rounded-xl overflow-hidden min-h-[600px]">
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-800 bg-slate-900">
          <div className="flex items-center gap-2">
            <BrainCircuit className="w-4 h-4 text-cyan-400" />
            <span className="font-semibold text-sm">Chat Cognitivo (Visão + Data + Neurônio)</span>
            <span className={`text-[10px] px-2 py-0.5 rounded-full ${wsConnected ? 'bg-emerald-950 text-emerald-300 border border-emerald-800' : 'bg-slate-800 text-slate-400'}`}>
              {wsConnected ? 'Escuta t < t_req ativa' : 'WS reconectando'}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            {ROLE_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                onClick={() => setRoleMode(opt.value)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
                  roleMode === opt.value ? 'bg-cyan-600 text-white' : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Cenários rápidos para verificação imediata */}
        <div className="flex flex-wrap gap-1.5 px-4 py-2 bg-slate-950/60 border-b border-slate-800/80">
          <span className="text-[11px] text-slate-500 mr-1 self-center">Testes rápidos:</span>
          {DEMO_SCENARIOS.map((sc) => (
            <button
              key={sc.label}
              onClick={() => {
                setRoleMode(sc.role);
                setDraft(sc.text);
              }}
              className="text-[11px] px-2 py-0.5 rounded bg-slate-800/80 hover:bg-slate-700 text-slate-300 border border-slate-700/60 cursor-pointer"
            >
              {sc.label}
            </button>
          ))}
        </div>

        {/* Histórico de turnos */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {turns.length === 0 && !pendingPreCall && (
            <div className="text-center py-12 text-slate-400 space-y-2 max-w-lg mx-auto">
              <Sparkles className="w-8 h-8 text-cyan-400 mx-auto opacity-80" />
              <p className="text-sm font-medium text-slate-200">Escuta Contínua Pré-Requisição Pronta</p>
              <p className="text-xs leading-relaxed">
                Comece a digitar abaixo (ou clique em um dos cenários acima) para ver o cálculo de{' '}
                <code className="text-cyan-300">Ω(t)</code>, seleção Top-K <code className="text-cyan-300">A_t</code>,
                intercepção prévia <code className="text-amber-300">C_pre</code> e roteamento híbrido em tempo real.
              </p>
            </div>
          )}

          {turns.map((t, idx) => (
            <div key={t.response.turn_id} className="space-y-2.5">
              <div className="flex justify-end">
                <div className="max-w-[82%] bg-cyan-950/60 border border-cyan-800/50 rounded-xl px-3.5 py-2.5 text-sm text-slate-100">
                  {t.userText}
                </div>
              </div>

              <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-3.5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 font-mono">{t.response.routing.target}</span>
                    <span className="text-slate-400 font-mono">
                      C(t)={t.response.routing.complexity_c.toFixed(2)} / Θ={t.response.routing.threshold_api.toFixed(2)}
                    </span>
                    <span className="text-slate-500 font-mono">{t.response.latency_ms} ms</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      onClick={() => handleFeedback(idx, 1.0)}
                      disabled={t.feedbackGiven !== undefined}
                      className={`flex items-center gap-1 px-2 py-0.5 rounded border cursor-pointer ${
                        t.feedbackGiven === 1.0
                          ? 'bg-emerald-900/60 border-emerald-600 text-emerald-200'
                          : 'bg-slate-900 border-slate-700 text-slate-300 hover:border-emerald-600'
                      }`}
                      title="Reconsolidação Hebbiana u_t = +1"
                    >
                      <ThumbsUp className="w-3 h-3" /> u=+1
                    </button>
                    <button
                      onClick={() => handleFeedback(idx, -0.8)}
                      disabled={t.feedbackGiven !== undefined}
                      className={`flex items-center gap-1 px-2 py-0.5 rounded border cursor-pointer ${
                        t.feedbackGiven === -0.8
                          ? 'bg-rose-900/60 border-rose-600 text-rose-200'
                          : 'bg-slate-900 border-slate-700 text-slate-300 hover:border-rose-600'
                      }`}
                      title="Penalização Hebbiana u_t = -0.8"
                    >
                      <ThumbsDown className="w-3 h-3" /> u=-0.8
                    </button>
                  </div>
                </div>

                <div className="text-sm text-slate-200 whitespace-pre-wrap leading-relaxed">{t.response.reply}</div>

                {/* Gaveta Cognitiva Visão + Data */}
                <details className="bg-slate-900/80 border border-slate-800/80 rounded-lg px-3 py-2 text-xs">
                  <summary className="cursor-pointer text-slate-300 font-medium flex items-center gap-2">
                    <Eye className="w-3.5 h-3.5 text-cyan-400" />
                    Rastro Cognitivo (A_t={t.response.attention_window.items.length}, Reavaliação, Roteamento)
                  </summary>
                  <div className="mt-2.5 space-y-2 text-[11px] text-slate-300">
                    <div>
                      <span className="text-slate-400">Roteamento:</span> {t.response.routing.reason}
                    </div>
                    <div>
                      <span className="text-slate-400">Reavaliação Cognitiva:</span> {t.response.reappraisal.deescalation_strategy}
                      {t.response.reappraisal.anti_sycophancy_triggered && (
                        <span className="ml-2 px-1.5 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-700">Anti-Sycophancy Ativo</span>
                      )}
                    </div>
                    {t.response.routing.sanitized_payload_preview && (
                      <pre className="p-2 rounded bg-slate-950 border border-slate-800 text-emerald-300 overflow-x-auto">
                        {t.response.routing.sanitized_payload_preview}
                      </pre>
                    )}
                    {t.response.epistemic_warnings.length > 0 && (
                      <div className="text-amber-300">
                        <span className="font-semibold">Alertas Data:</span> {t.response.epistemic_warnings.join(' | ')}
                      </div>
                    )}
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {t.response.attention_window.items.map((it) => (
                        <span key={it.neuron.id} className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 font-mono">
                          {it.neuron.epistemic_type} ε={it.neuron.confidence.toFixed(2)} a={it.neuron.activation.toFixed(2)} — {it.neuron.content.slice(0, 42)}
                        </span>
                      ))}
                    </div>
                  </div>
                </details>
              </div>
            </div>
          ))}

          {/* Cartão Interativo de Chamada Prévia C_pre */}
          {pendingPreCall && pendingPreCall.response.pre_call.pre_call && (
            <div className="bg-amber-950/30 border-2 border-amber-500/70 rounded-xl p-4 space-y-3 shadow-lg shadow-amber-950/30">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-amber-300 font-semibold text-sm">
                  <AlertTriangle className="w-4 h-4" />
                  <span>{pendingPreCall.response.pre_call.pre_call.title}</span>
                </div>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-amber-900/60 text-amber-200">
                  Ω={pendingPreCall.response.pre_call.omega.toFixed(2)} ≥ Θ={pendingPreCall.response.pre_call.threshold.toFixed(2)}
                </span>
              </div>
              <p className="text-sm text-slate-200">{pendingPreCall.response.pre_call.pre_call.message}</p>
              <div className="flex flex-wrap gap-2">
                {pendingPreCall.response.pre_call.pre_call.options.map((opt) => (
                  <button
                    key={opt}
                    onClick={() => {
                      if (opt.toLowerCase().includes('cancelar')) {
                        setPendingPreCall(null);
                      } else {
                        submitMessage(pendingPreCall.originalText, opt, true);
                      }
                    }}
                    className="px-3 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/35 border border-amber-500/50 text-amber-100 text-xs font-medium cursor-pointer"
                  >
                    {opt}
                  </button>
                ))}
              </div>
              <div className="flex gap-2 pt-1">
                <input
                  value={customCalibration}
                  onChange={(e) => setCustomCalibration(e.target.value)}
                  placeholder="Ou digite uma calibração/parâmetro específico..."
                  className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-100"
                />
                <button
                  onClick={() => {
                    if (customCalibration.trim()) {
                      const cal = customCalibration;
                      setCustomCalibration('');
                      submitMessage(pendingPreCall.originalText, cal, true);
                    }
                  }}
                  className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium cursor-pointer"
                >
                  Confirmar e prosseguir
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Caixa de Entrada */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitMessage(draft);
          }}
          className="p-3 border-t border-slate-800 bg-slate-900 flex gap-2"
        >
          <input
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Digite sua instrução (a triagem prévia Ω(t) analisa ao vivo enquanto você escreve)..."
            className="flex-1 bg-slate-950 border border-slate-700 focus:border-cyan-500 outline-none rounded-lg px-3.5 py-2 text-sm text-slate-100"
          />
          <button
            type="submit"
            disabled={loading || !draft.trim()}
            className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 text-white text-sm font-medium cursor-pointer"
          >
            <Send className="w-4 h-4" />
            <span>{loading ? 'Processando...' : 'Enviar'}</span>
          </button>
        </form>
      </div>

      {/* Coluna Lateral: Radar Pré-Requisição em Tempo Real */}
      <div className="lg:col-span-4 space-y-4">
        <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 font-semibold text-sm">
              <Zap className="w-4 h-4 text-amber-400" />
              <span>Radar Pré-Requisição Ω(t)</span>
            </div>
            <button
              onClick={async () => {
                await jardaApi.resetFatigue();
                if (liveEval) setLiveEval({ ...liveEval, fatigue: 0 });
                onDataMutated();
              }}
              className="flex items-center gap-1 text-[11px] px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
              title="Zerar fadiga F(t)"
            >
              <RotateCcw className="w-3 h-3" /> Reset F(t)
            </button>
          </div>

          <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex items-center justify-between">
            <div>
              <div className="text-[11px] text-slate-400">Índice de Intervenção Ω(t)</div>
              <div className={`text-2xl font-bold font-mono ${(liveEval?.omega ?? 0) >= (liveEval?.threshold ?? 0.68) ? 'text-amber-400' : 'text-cyan-300'}`}>
                {(liveEval?.omega ?? 0).toFixed(3)}
              </div>
            </div>
            <div className="text-right">
              <div className="text-[11px] text-slate-400">Limiar Θ_call</div>
              <div className="text-sm font-mono text-slate-300">{(liveEval?.threshold ?? 0.68).toFixed(2)}</div>
              {liveEval?.should_call ? (
                <span className="inline-flex items-center gap-1 text-[10px] text-amber-300 mt-0.5">
                  <AlertTriangle className="w-3 h-3" /> C_pre pronto
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 text-[10px] text-emerald-400 mt-0.5">
                  <CheckCircle2 className="w-3 h-3" /> Fluxo direto
                </span>
              )}
            </div>
          </div>

          <div className="space-y-2.5">
            <MeterBar label="Risk(t)" value={liveEval?.risk ?? 0} color="bg-rose-500" />
            <MeterBar label="Ambiguity(t)" value={liveEval?.ambiguity ?? 0} color="bg-amber-400" />
            <MeterBar label="Opportunity(t)" value={liveEval?.opportunity ?? 0} color="bg-cyan-400" />
            <MeterBar label="Conflict(t) (e_ji < 0)" value={liveEval?.conflict ?? 0} color="bg-orange-500" />
            <MeterBar label="Fadiga F(t)" value={liveEval?.fatigue ?? 0} color="bg-violet-400" />
          </div>

          {liveEval?.critical_override && (
            <div className="p-2 rounded bg-rose-950/70 border border-rose-700 text-[11px] text-rose-200">
              Override de Risco Crítico ativo: penalidade de fadiga reduzida para não silenciar alerta.
            </div>
          )}
        </div>

        {/* Prévia Ao Vivo da Janela A_t */}
        <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-2.5">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <Cpu className="w-4 h-4 text-emerald-400" />
            <span>Janela de Atenção Top-K (A_t)</span>
          </div>
          <div className="space-y-2 max-h-64 overflow-y-auto">
            {(liveEval?.attention_preview ?? []).length === 0 ? (
              <div className="text-xs text-slate-500">Digite algo para ativar neurônios associados por HNSW + spreading activation.</div>
            ) : (
              (liveEval?.attention_preview ?? []).map((item) => (
                <div key={String(item.id)} className="p-2 rounded-lg bg-slate-950 border border-slate-800 text-xs space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] font-mono text-cyan-300">
                      {String(item.epistemic_type)}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">
                      P={Number(item.score).toFixed(2)} | a={Number(item.activation).toFixed(2)} | ε={Number(item.confidence).toFixed(2)}
                    </span>
                  </div>
                  <div className="text-slate-200">{String(item.content)}</div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
