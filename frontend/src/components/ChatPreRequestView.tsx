import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BrainCircuit,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Globe,
  Loader2,
  Pencil,
  Send,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  X,
} from 'lucide-react';
import { jardaApi } from '../api';
import type { AgentRole, AllostaticState, ChatResponse, PreCallEvaluation } from '../types';
import { MarkdownRenderer } from './MarkdownRenderer';

interface Props {
  onAllostasisChange: (state: AllostaticState) => void;
  onDataMutated: () => void;
  resetSignal?: number;
  activeModel?: string;
}

interface TurnEntry {
  userText: string;
  response: ChatResponse;
  feedbackGiven?: number;
  thinkingOpen?: boolean;
  approvedWebResults?: Array<{ title: string; url: string; untrusted_excerpt: string }>;
}

const ROLE_OPTIONS: Array<{ value: AgentRole; label: string }> = [
  { value: 'assistant', label: 'Assistente' },
  { value: 'programmer', label: 'Programador' },
  { value: 'researcher', label: 'Pesquisador Web' },
  { value: 'autonomous', label: 'Autônomo' },
];

const DEMO_SCENARIOS = [
  { label: 'Consulta Local', role: 'assistant' as AgentRole, text: 'Qual GPU e memória temos configuradas neste computador?' },
  { label: 'Pesquisa Web', role: 'researcher' as AgentRole, text: 'Quais são as novidades mais recentes sobre Python 3.13 e FastAPI?' },
  { label: 'Ambiguidade (C_pre)', role: 'assistant' as AgentRole, text: 'Arruma isso aí ou muda aquilo?' },
  { label: 'Arquitetura (C(t))', role: 'programmer' as AgentRole, text: 'Projete uma arquitetura multi-arquivo para refatorar e depurar o pipeline de migração e benchmark distribuído.' },
];

export function ChatPreRequestView({ onAllostasisChange, onDataMutated, resetSignal = 0, activeModel = 'qwen2.5-coder:7b' }: Props) {
  const [roleMode, setRoleMode] = useState<AgentRole>('assistant');
  const [draft, setDraft] = useState('');
  const [liveEval, setLiveEval] = useState<(PreCallEvaluation & { attention_preview?: Array<Record<string, unknown>> }) | null>(null);
  const [turns, setTurns] = useState<TurnEntry[]>([]);
  const [pendingPreCall, setPendingPreCall] = useState<{ originalText: string; response: ChatResponse } | null>(null);
  const [customCalibration, setCustomCalibration] = useState('');
  const [loading, setLoading] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState('');
  const wsRef = useRef<WebSocket | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (resetSignal > 0) {
      setTurns([]);
      setPendingPreCall(null);
      setDraft('');
    }
  }, [resetSignal]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns, loading, pendingPreCall]);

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
        setTurns((prev) => [
          ...prev,
          {
            userText: resolution ? `${text} (${resolution})` : text,
            response: res,
            thinkingOpen: false,
          },
        ]);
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

  async function handleInlineApproval(turnIdx: number, approvalId: string, approve: boolean) {
    const res = await jardaApi.decideApproval(approvalId, approve);
    if (approve && res.execution?.items) {
      setTurns((prev) =>
        prev.map((t, i) => (i === turnIdx ? { ...t, approvedWebResults: res.execution.items } : t)),
      );
    }
    onDataMutated();
  }

  function toggleThinking(idx: number) {
    setTurns((prev) => prev.map((t, i) => (i === idx ? { ...t, thinkingOpen: !t.thinkingOpen } : t)));
  }

  function copyReply(idx: number, text: string) {
    navigator.clipboard.writeText(text).then(() => {
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx(null), 1800);
    }).catch(() => {});
  }

  return (
    <div className="flex flex-col h-full max-w-4xl mx-auto w-full">
      {/* Área de mensagens */}
      <div className="flex-1 overflow-y-auto px-2 sm:px-4 py-6 space-y-6">
        {turns.length === 0 && !pendingPreCall && (
          <div className="py-12 text-center space-y-6 max-w-2xl mx-auto">
            <div className="inline-flex items-center justify-center w-12 h-12 rounded-2xl bg-gradient-to-br from-sky-500/20 to-indigo-500/20 border border-sky-400/30">
              <Sparkles className="w-6 h-6 text-sky-400" />
            </div>
            <div className="space-y-2">
              <h1 className="text-2xl sm:text-3xl font-medium bg-gradient-to-r from-sky-300 via-indigo-200 to-purple-300 bg-clip-text text-transparent">
                Olá! Como posso ajudar hoje?
              </h1>
              <p className="text-sm text-slate-400">
                Motor local ativo com <span className="text-slate-200 font-medium">Ollama: {activeModel}</span> ·
                Escuta pré-requisição {wsConnected ? 'ativa' : 'reconectando'}
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left pt-2">
              {DEMO_SCENARIOS.map((sc) => (
                <button
                  key={sc.label}
                  onClick={() => {
                    setRoleMode(sc.role);
                    setDraft(sc.text);
                  }}
                  className="p-3.5 rounded-2xl bg-[#1e1f20] hover:bg-[#282a2c] border border-white/10 transition text-left cursor-pointer group"
                >
                  <div className="text-xs font-medium text-sky-300 mb-1">{sc.label}</div>
                  <div className="text-xs text-slate-400 group-hover:text-slate-200 line-clamp-2">{sc.text}</div>
                </button>
              ))}
            </div>
          </div>
        )}

        {turns.map((t, idx) => {
          const queuedWebEvents = (t.response.tool_events ?? []).filter(
            (ev) => ev.tool === 'web_tools.search' && (ev.result as Record<string, unknown>)?.queued,
          );
          const okWebEvents = (t.response.tool_events ?? []).filter(
            (ev) => ev.tool === 'web_tools.search' && (ev.result as Record<string, unknown>)?.ok,
          );

          return (
            <div key={t.response.turn_id} className="space-y-4">
              {/* Mensagem do usuário */}
              <div className="flex justify-end group">
                {editingIdx === idx ? (
                  <div className="w-full max-w-xl bg-[#282a2c] border border-sky-500/40 rounded-2xl p-3 space-y-2">
                    <textarea
                      value={editDraft}
                      onChange={(e) => setEditDraft(e.target.value)}
                      rows={2}
                      className="w-full bg-[#131314] border border-white/10 rounded-xl p-2 text-sm text-slate-100 focus:outline-none"
                    />
                    <div className="flex justify-end gap-2">
                      <button
                        onClick={() => setEditingIdx(null)}
                        className="px-3 py-1 rounded-lg bg-white/5 text-xs text-slate-300 cursor-pointer"
                      >
                        Cancelar
                      </button>
                      <button
                        onClick={() => {
                          const textToSend = editDraft.trim();
                          setEditingIdx(null);
                          if (textToSend) submitMessage(textToSend, undefined, true);
                        }}
                        className="px-3 py-1 rounded-lg bg-sky-600 hover:bg-sky-500 text-xs text-white cursor-pointer"
                      >
                        Reenviar
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="flex items-start gap-2 max-w-[85%]">
                    <button
                      onClick={() => {
                        setEditingIdx(idx);
                        setEditDraft(t.userText);
                      }}
                      title="Editar e reenviar prompt"
                      className="opacity-0 group-hover:opacity-100 mt-2 p-1.5 rounded-full hover:bg-white/10 text-slate-400 hover:text-slate-200 transition cursor-pointer"
                    >
                      <Pencil className="w-3.5 h-3.5" />
                    </button>
                    <div className="bg-[#282a2c] text-slate-100 rounded-3xl rounded-tr-sm px-4 py-2.5 text-[15px] leading-relaxed">
                      {t.userText}
                    </div>
                  </div>
                )}
              </div>

              {/* Resposta do Jarda */}
              <div className="flex items-start gap-3.5">
                <div className="w-8 h-8 rounded-full bg-gradient-to-br from-sky-500/30 to-indigo-500/30 border border-sky-400/30 flex items-center justify-center shrink-0 mt-0.5">
                  <Sparkles className="w-4 h-4 text-sky-400" />
                </div>

                <div className="flex-1 min-w-0 space-y-3">
                  {/* Bloco de Pensamento Visível (estilo Gemini) */}
                  <div className="rounded-2xl bg-[#1e1f20] border border-white/10 overflow-hidden">
                    <button
                      type="button"
                      onClick={() => toggleThinking(idx)}
                      className="w-full flex items-center justify-between px-3.5 py-2.5 text-xs text-slate-300 hover:bg-white/5 transition cursor-pointer"
                    >
                      <span className="flex items-center gap-2 font-medium">
                        <BrainCircuit className="w-4 h-4 text-sky-400" />
                        <span>Mostrar pensamento</span>
                        <span className="text-[11px] font-mono text-slate-500">
                          Ω={t.response.pre_call.omega.toFixed(2)} · A_t={t.response.attention_window.items.length} · {t.response.routing.target}
                        </span>
                      </span>
                      {t.thinkingOpen ? (
                        <ChevronDown className="w-4 h-4 text-slate-400" />
                      ) : (
                        <ChevronRight className="w-4 h-4 text-slate-400" />
                      )}
                    </button>

                    {t.thinkingOpen && (
                      <div className="px-4 pb-3.5 pt-1 border-t border-white/10 space-y-2.5 text-xs text-slate-300 bg-[#18191a]">
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 font-mono text-[11px]">
                          <div className="bg-[#131314] rounded-lg px-2.5 py-1.5 border border-white/5">
                            <span className="text-slate-500">Risco:</span> {t.response.pre_call.risk.toFixed(2)}
                          </div>
                          <div className="bg-[#131314] rounded-lg px-2.5 py-1.5 border border-white/5">
                            <span className="text-slate-500">Ambig.:</span> {t.response.pre_call.ambiguity.toFixed(2)}
                          </div>
                          <div className="bg-[#131314] rounded-lg px-2.5 py-1.5 border border-white/5">
                            <span className="text-slate-500">Oport.:</span> {t.response.pre_call.opportunity.toFixed(2)}
                          </div>
                          <div className="bg-[#131314] rounded-lg px-2.5 py-1.5 border border-white/5">
                            <span className="text-slate-500">C(t):</span> {t.response.routing.complexity_c.toFixed(2)}
                          </div>
                        </div>

                        <div>
                          <span className="text-slate-400 font-medium">Roteamento:</span> {t.response.routing.reason}
                        </div>

                        <div>
                          <span className="text-slate-400 font-medium">Reavaliação Cognitiva:</span>{' '}
                          {t.response.reappraisal.deescalation_strategy}
                          {t.response.reappraisal.anti_sycophancy_triggered && (
                            <span className="ml-2 px-1.5 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-700">
                              Anti-Sycophancy Ativo
                            </span>
                          )}
                        </div>

                        {t.response.epistemic_warnings.length > 0 && (
                          <div className="text-amber-300">
                            <span className="font-semibold">Alertas Epistêmicos:</span>{' '}
                            {t.response.epistemic_warnings.join(' | ')}
                          </div>
                        )}

                        {t.response.attention_window.items.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-slate-400 font-medium">Memórias ativadas (A_t):</div>
                            <div className="flex flex-wrap gap-1.5">
                              {t.response.attention_window.items.map((it) => (
                                <span
                                  key={it.neuron.id}
                                  className="px-2 py-0.5 rounded-lg bg-[#131314] border border-white/10 font-mono text-[11px]"
                                >
                                  {it.neuron.epistemic_type} ε={it.neuron.confidence.toFixed(2)} — {it.neuron.content.slice(0, 48)}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Aprovação Web Inline se a busca foi enfileirada no chat */}
                  {queuedWebEvents.map((ev, evIdx) => {
                    const resObj = ev.result as { approval?: { id: string; description?: string; payload?: Record<string, unknown> } };
                    if (!resObj.approval || t.approvedWebResults) return null;
                    return (
                      <div key={evIdx} className="p-3 rounded-xl bg-amber-950/30 border border-amber-500/40 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
                        <span className="flex items-center gap-2">
                          <Globe className="w-4 h-4 text-amber-400" />
                          <span>Permissão de internet necessária: <strong>{String(resObj.approval.payload?.query ?? resObj.approval.description)}</strong></span>
                        </span>
                        <div className="flex gap-2">
                          <button
                            onClick={() => handleInlineApproval(idx, resObj.approval!.id, true)}
                            className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white cursor-pointer"
                          >
                            <Check className="w-3.5 h-3.5" /> Aprovar
                          </button>
                          <button
                            onClick={() => handleInlineApproval(idx, resObj.approval!.id, false)}
                            className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-rose-600 hover:bg-rose-500 text-white cursor-pointer"
                          >
                            <X className="w-3.5 h-3.5" /> Rejeitar
                          </button>
                        </div>
                      </div>
                    );
                  })}

                  {/* Resultados Web (aprovados inline ou diretos) */}
                  {(t.approvedWebResults || okWebEvents.length > 0) && (
                    <div className="p-3 rounded-xl bg-[#1e1f20] border border-sky-500/20 space-y-2 text-xs">
                      <div className="flex items-center gap-1.5 text-sky-300 font-medium">
                        <Globe className="w-3.5 h-3.5" /> Fontes Web Consultadas
                      </div>
                      {(
                        t.approvedWebResults ??
                        ((okWebEvents[0]?.result as { items?: Array<{ title: string; url: string; untrusted_excerpt: string }> })?.items ?? [])
                      ).map((item, rIdx) => (
                        <div key={rIdx} className="p-2 rounded-lg bg-[#131314] border border-white/5">
                          <a
                            href={item.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="text-sky-400 hover:underline font-medium"
                          >
                            {item.title || item.url}
                          </a>
                          <div className="text-[11px] text-slate-400 mt-0.5 line-clamp-2">{item.untrusted_excerpt}</div>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Resposta formatada em Markdown + links clicáveis */}
                  <MarkdownRenderer content={t.response.reply} />

                  {/* Barra de ações discreta */}
                  <div className="flex flex-wrap items-center gap-2 pt-1 text-[11px] text-slate-500">
                    <button
                      onClick={() => copyReply(idx, t.response.reply)}
                      className="flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-white/5 hover:text-slate-300 cursor-pointer"
                    >
                      {copiedIdx === idx ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      <span>{copiedIdx === idx ? 'Copiado' : 'Copiar'}</span>
                    </button>
                    <button
                      onClick={() => handleFeedback(idx, 1.0)}
                      disabled={t.feedbackGiven !== undefined}
                      className={`flex items-center gap-1 px-2 py-1 rounded-lg cursor-pointer ${
                        t.feedbackGiven === 1.0 ? 'text-emerald-400 bg-emerald-500/10' : 'hover:bg-white/5 hover:text-slate-300'
                      }`}
                      title="Reforço Hebbiano positivo"
                    >
                      <ThumbsUp className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() => handleFeedback(idx, -0.8)}
                      disabled={t.feedbackGiven !== undefined}
                      className={`flex items-center gap-1 px-2 py-1 rounded-lg cursor-pointer ${
                        t.feedbackGiven === -0.8 ? 'text-rose-400 bg-rose-500/10' : 'hover:bg-white/5 hover:text-slate-300'
                      }`}
                      title="Penalização Hebbiana"
                    >
                      <ThumbsDown className="w-3.5 h-3.5" />
                    </button>
                    <span className="ml-auto font-mono">{t.response.latency_ms} ms</span>
                  </div>
                </div>
              </div>
            </div>
          );
        })}

        {/* Chamada Prévia C_pre */}
        {pendingPreCall && pendingPreCall.response.pre_call.pre_call && (
          <div className="bg-amber-950/30 border border-amber-500/50 rounded-2xl p-4 space-y-3">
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
                  className="px-3 py-1.5 rounded-xl bg-amber-500/20 hover:bg-amber-500/35 border border-amber-500/40 text-amber-100 text-xs font-medium cursor-pointer"
                >
                  {opt}
                </button>
              ))}
            </div>
            <div className="flex gap-2">
              <input
                value={customCalibration}
                onChange={(e) => setCustomCalibration(e.target.value)}
                placeholder="Ou digite uma calibração específica..."
                className="flex-1 bg-[#131314] border border-white/10 rounded-xl px-3 py-1.5 text-xs text-slate-100 focus:outline-none"
              />
              <button
                onClick={() => {
                  if (customCalibration.trim()) {
                    const cal = customCalibration;
                    setCustomCalibration('');
                    submitMessage(pendingPreCall.originalText, cal, true);
                  }
                }}
                className="px-3 py-1.5 rounded-xl bg-amber-600 hover:bg-amber-500 text-white text-xs font-medium cursor-pointer"
              >
                Enviar
              </button>
            </div>
          </div>
        )}

        {loading && (
          <div className="flex items-center gap-3 text-sm text-slate-400">
            <div className="w-8 h-8 rounded-full bg-sky-500/20 border border-sky-400/30 flex items-center justify-center">
              <Loader2 className="w-4 h-4 text-sky-400 animate-spin" />
            </div>
            <span>Pensando e consultando grafo cognitivo...</span>
          </div>
        )}

        <div ref={endRef} />
      </div>

      {/* Caixa de Entrada Estilo Gemini */}
      <div className="px-2 sm:px-4 pb-4 pt-2">
        <div className="bg-[#1e1f20] border border-white/15 rounded-3xl p-3 shadow-xl space-y-2.5">
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                submitMessage(draft);
              }
            }}
            rows={2}
            placeholder="Pergunte ao Jarda..."
            className="w-full bg-transparent px-2 py-1 text-[15px] text-slate-100 placeholder-slate-500 resize-none focus:outline-none"
          />

          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex flex-wrap items-center gap-1.5">
              {ROLE_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setRoleMode(opt.value)}
                  className={`px-2.5 py-1 rounded-full text-xs font-medium transition cursor-pointer ${
                    roleMode === opt.value
                      ? 'bg-sky-500/20 text-sky-300 border border-sky-400/40'
                      : 'bg-white/5 text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
              {liveEval && (
                <span className="text-[11px] font-mono text-slate-500 ml-1">
                  Ω={liveEval.omega.toFixed(2)}
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={() => submitMessage(draft)}
              disabled={loading || !draft.trim()}
              className="p-2.5 rounded-full bg-sky-500 hover:bg-sky-400 disabled:opacity-30 text-slate-950 transition cursor-pointer"
              title="Enviar"
            >
              <Send className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
