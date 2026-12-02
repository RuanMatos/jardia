import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, BrainCircuit, CheckCircle2, Cpu, Eye, RotateCcw, Sparkles, Zap } from 'lucide-react';
import { jardaApi } from '../api';
import type { AgentRole, AllostaticState, PreCallEvaluation, AttentionWindow, GovernanceStatus } from '../types';

interface Props {
  roleMode: AgentRole;
  onAllostasisChange: (state: AllostaticState) => void;
  onNetworkModeChange: (mode: string) => void;
}

function MeterBar({ label, value, color, threshold }: { label: string; value: number; color: string; threshold?: number }) {
  const showThreshold = threshold !== undefined && value >= threshold;
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[11px]">
        <span className="text-slate-400">{label}</span>
        <span className={`font-mono text-slate-200 ${showThreshold ? 'text-amber-400' : ''}`}>{value.toFixed(2)}</span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
        <div className={`h-full rounded-full transition-all duration-200 ${color}`} style={{ width: `${Math.min(100, Math.max(0, value * 100))}%` }} />
      </div>
      {showThreshold && <span className="text-[10px] text-amber-400">≥ limiar</span>}
    </div>
  );
}

export function CognitiveRadar({ roleMode, onAllostasisChange, onNetworkModeChange }: Props) {
  const [status, setStatus] = useState<GovernanceStatus | null>(null);
  const [evalData, setEvalData] = useState<PreCallEvaluation & { attention_preview?: Array<Record<string, unknown>> } | null>(null);
  const [attentionWindow, setAttentionWindow] = useState<AttentionWindow | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const draftDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    // Fetch initial graph data for attention window
    jardaApi.getGraph().then(data => {
      if (data.attention_window) {
        setAttentionWindow(data.attention_window);
      }
      if (data.network_mode) {
        onNetworkModeChange(data.network_mode);
      }
    }).catch(console.error);

    // Fetch governance status
    jardaApi.getStatus().then(setStatus).catch(console.error);

    // Connect WebSocket for real-time pre-request evaluation
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/pre-request`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data);
        setEvalData(parsed);
        if (parsed.allostasis) {
          onAllostasisChange(parsed.allostasis);
        }
      } catch {
        // ignore parse noise
      }
    };

    return () => ws.close();
  }, [onAllostasisChange, onNetworkModeChange]);

  function sendDraft(draft: string) {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ draft, role_mode: roleMode }));
    }
  }

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4 h-full overflow-y-auto">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Zap className="w-4 h-4 text-amber-400" />
          <span>Radar Pré-Requisição Ω(t)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className={`text-[10px] px-2 py-0.5 rounded-full ${wsConnected ? 'bg-emerald-950 text-emerald-300 border border-emerald-800' : 'bg-slate-800 text-slate-400'}`}>
            {wsConnected ? 'Escuta t < t_req ativa' : 'WS reconectando'}
          </span>
          <button
            onClick={async () => {
              await jardaApi.resetFatigue();
              if (evalData) setEvalData({ ...evalData, fatigue: 0 });
            }}
            className="text-[10px] px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
            title="Zerar fadiga F(t)"
          >
            <RotateCcw className="w-3 h-3 inline" /> Reset F(t)
          </button>
        </div>
      </div>

      {/* Omega & Threshold */}
      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex items-center justify-between">
        <div>
          <div className="text-[11px] text-slate-400">Índice de Intervenção Ω(t)</div>
          <div className={`text-2xl font-bold font-mono ${(evalData?.omega ?? 0) >= (evalData?.threshold ?? 0.68) ? 'text-amber-400' : 'text-cyan-300'}`}>
            {(evalData?.omega ?? 0).toFixed(3)}
          </div>
        </div>
        <div className="text-right">
          <div className="text-[11px] text-slate-400">Limiar Θ_call</div>
          <div className="text-sm font-mono text-slate-300">{(evalData?.threshold ?? 0.68).toFixed(2)}</div>
          {evalData?.should_call ? (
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

      {/* Component Bars */}
      <div className="space-y-2.5">
        <MeterBar label="Risk(t)" value={evalData?.risk ?? 0} color="bg-rose-500" threshold={evalData?.tau_risk ?? 0.7} />
        <MeterBar label="Ambiguity(t)" value={evalData?.ambiguity ?? 0} color="bg-amber-400" threshold={evalData?.tau_amb ?? 0.65} />
        <MeterBar label="Opportunity(t)" value={evalData?.opportunity ?? 0} color="bg-cyan-400" threshold={evalData?.tau_opp ?? 0.75} />
        <MeterBar label="Conflict(t) (e_ji < 0)" value={evalData?.conflict ?? 0} color="bg-orange-500" />
        <MeterBar label="Fadiga F(t)" value={evalData?.fatigue ?? 0} color="bg-violet-400" />
      </div>

      {evalData?.critical_override && (
        <div className="p-2 rounded bg-rose-950/70 border border-rose-700 text-[11px] text-rose-200">
          Override de Risco Crítico ativo: penalidade de fadiga reduzida para não silenciar alerta.
        </div>
      )}

      {/* Attention Window A_t */}
      <div className="space-y-2.5 pt-2 border-t border-slate-800">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Cpu className="w-4 h-4 text-emerald-400" />
          <span>Janela de Atenção Top-K (A_t)</span>
        </div>
        <div className="space-y-2 max-h-64 overflow-y-auto">
          {(!evalData?.attention_preview || evalData.attention_preview.length === 0) ? (
            <div className="text-xs text-slate-500">Digite algo para ativar neurônios associados por HNSW + spreading activation.</div>
          ) : (
            (evalData.attention_preview ?? []).map((item: Record<string, unknown>) => (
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
  );
}

// Need to add useRef import