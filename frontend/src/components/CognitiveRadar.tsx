import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, BrainCircuit, CheckCircle2, Cpu, Eye, RotateCcw, Sparkles, Zap, History, Heart, Activity, Brain, Info, AlertCircle, TrendingUp, TrendingDown, Minus } from 'lucide-react';
import { jardaApi } from '../api';
import type { AgentRole, AllostaticState, PreCallEvaluation, AttentionWindow, GovernanceStatus } from '../types';

interface Props {
  roleMode: AgentRole;
  onAllostasisChange: (state: AllostaticState) => void;
  onNetworkModeChange: (mode: string) => void;
}

interface FatigueHistoryItem {
  timestamp: number;
  fatigue: number;
  omega: number;
  threshold: number;
  should_call: boolean;
  turn_id: string;
}

interface FatigueTrend {
  trend: 'increasing' | 'decreasing' | 'stable';
  slope: number;
  current_fatigue: number;
  avg_fatigue: number;
}

function MeterBar({ label, value, color, threshold, description }: { 
  label: string; 
  value: number; 
  color: string; 
  threshold?: number;
  description?: string;
}) {
  const showThreshold = threshold !== undefined && value >= threshold;
  const [hovered, setHovered] = useState(false);
  
  return (
    <div className="space-y-1 group" onMouseEnter={() => setHovered(true)} onMouseLeave={() => setHovered(false)}>
      <div className="flex justify-between items-center text-[11px]">
        <span className="text-slate-400 flex items-center gap-1 group-hover:text-slate-200 transition-colors">
          {label}
          {description && (
            <span className="relative inline-flex" title={description}>
              <Info className="w-3 h-3 opacity-50 group-hover:opacity-100 cursor-help text-slate-500" />
            </span>
          )}
        </span>
        <span className={`font-mono text-slate-200 ${showThreshold ? 'text-amber-400' : ''}`}>
          {value.toFixed(2)}
          {threshold !== undefined && (
            <span className="text-[9px] ml-1 text-slate-500">/ {threshold.toFixed(2)}</span>
          )}
        </span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden relative group-hover:h-2 transition-all">
        <div className={`h-full rounded-full transition-all duration-300 ${color}`} 
          style={{ width: `${Math.min(100, Math.max(0, value * 100))}%` }} />
        {threshold !== undefined && (
          <div className="absolute top-0 bottom-0 border-l border-amber-400/50" 
            style={{ left: `${Math.min(100, threshold * 100)}%` }} 
            title={`Limiar: ${threshold.toFixed(2)}`} />
        )}
      </div>
      {showThreshold && <span className="text-[10px] text-amber-400 flex items-center gap-1"><AlertCircle className="w-2.5 h-2.5" /> ≥ limiar</span>}
      {hovered && description && (
        <div className="absolute z-10 mt-1 px-2 py-1 bg-slate-950 border border-slate-700 rounded text-[10px] text-slate-300 whitespace-nowrap">
          {description}
        </div>
      )}
    </div>
  );
}

export function CognitiveRadar({ roleMode, onAllostasisChange, onNetworkModeChange }: Props) {
  const [status, setStatus] = useState<GovernanceStatus | null>(null);
  const [evalData, setEvalData] = useState<PreCallEvaluation & { attention_preview?: Array<Record<string, unknown>> } | null>(null);
  const [attentionWindow, setAttentionWindow] = useState<AttentionWindow | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [fatigueHistory, setFatigueHistory] = useState<FatigueHistoryItem[]>([]);
  const [fatigueTrend, setFatigueTrend] = useState<FatigueTrend | null>(null);
  const [showFatigueHistory, setShowFatigueHistory] = useState(false);
  const [emotionalState, setEmotionalState] = useState<{ state: string; interests?: any } | null>(null);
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

    // Fetch fatigue history and emotional state
    const fetchExtras = async () => {
      try {
        const [historyRes, emotionRes] = await Promise.all([
          jardaApi.getFatigueHistory(50),
          jardaApi.getPersonality()
        ]);
        setFatigueHistory(historyRes.history || []);
        setFatigueTrend(historyRes.trend);
        setEmotionalState(emotionRes);
      } catch (e) {
        console.error('Failed to fetch extras:', e);
      }
    };
    
    fetchExtras();
    const interval = setInterval(fetchExtras, 5000); // Refresh every 5s

    return () => {
      ws.close();
      clearInterval(interval);
    };
  }, [onAllostasisChange, onNetworkModeChange]);

  function sendDraft(draft: string) {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ draft, role_mode: roleMode }));
    }
  }

  const getEmotionalIcon = (state: string) => {
    switch (state) {
      case 'feliz': return <Heart className="w-4 h-4 text-emerald-400" />;
      case 'chateado': return <AlertTriangle className="w-4 h-4 text-amber-400" />;
      case 'furioso': return <AlertCircle className="w-4 h-4 text-rose-400" />;
      case 'cansado': return <Activity className="w-4 h-4 text-violet-400" />;
      default: return <Brain className="w-4 h-4 text-cyan-400" />;
    }
  };

  const getTrendIcon = (trend: string) => {
    switch (trend) {
      case 'increasing': return <TrendingUp className="w-3 h-3 text-rose-400" />;
      case 'decreasing': return <TrendingDown className="w-3 h-3 text-emerald-400" />;
      default: return <Minus className="w-3 h-3 text-slate-400" />;
    }
  };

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
          <button
            onClick={() => setShowFatigueHistory(!showFatigueHistory)}
            className="text-[10px] px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
            title={showFatigueHistory ? 'Ocultar histórico F(t)' : 'Ver histórico F(t)'}
          >
            <History className="w-3 h-3 inline" /> {showFatigueHistory ? 'Ocultar' : 'Histórico'}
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
        <MeterBar 
          label="Risk(t)" 
          value={evalData?.risk ?? 0} 
          color="bg-rose-500" 
          threshold={evalData?.tau_risk ?? 0.7}
          description="Probabilidade de ação irreversível ou perigosa. Acima do limiar dispara pre-call."
        />
        <MeterBar 
          label="Ambiguity(t)" 
          value={evalData?.ambiguity ?? 0} 
          color="bg-amber-400" 
          threshold={evalData?.tau_amb ?? 0.65}
          description="Grau de incerteza semântica na entrada. Alta ambiguidade pede calibração prévia."
        />
        <MeterBar 
          label="Opportunity(t)" 
          value={evalData?.opportunity ?? 0} 
          color="bg-cyan-400" 
          threshold={evalData?.tau_opp ?? 0.75}
          description="Potencial de descoberta valiosa. Alta oportunidade incentiva busca ativa."
        />
        <MeterBar 
          label="Conflict(t) (e_ji < 0)" 
          value={evalData?.conflict ?? 0} 
          color="bg-orange-500"
          description="Soma de inibições laterais ativas. Conflitos altos exigem resolução."
        />
        <MeterBar 
          label="Fadiga F(t)" 
          value={evalData?.fatigue ?? 0} 
          color="bg-violet-400"
          description="Fadiga acumulada de chamadas prévias. Alta fadiga suprime chamadas não-críticas."
        />
      </div>

      {evalData?.critical_override && (
        <div className="p-2 rounded bg-rose-950/70 border border-rose-700 text-[11px] text-rose-200 flex items-center gap-2">
          <AlertTriangle className="w-3 h-3 flex-shrink-0" />
          <span>Override de Risco Crítico ativo: penalidade de fadiga reduzida para não silenciar alerta.</span>
        </div>
      )}

      {/* Emotional State */}
      {emotionalState && (
        <div className="p-2 rounded bg-slate-950/50 border border-slate-700/50 flex items-center gap-2">
          {getEmotionalIcon(emotionalState.state)}
          <div className="flex-1">
            <div className="text-xs font-medium text-slate-300 capitalize">Estado: {emotionalState.state}</div>
            <div className="text-[10px] text-slate-500">
              Impacta tom da resposta, verbosidade e propensão a pre-call.
            </div>
          </div>
          {emotionalState.interests && (
            <button className="text-[10px] px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-cyan-300"
              title="Ver interesses">
              Interesses ({Object.keys(emotionalState.interests.interests || {}).length})
            </button>
          )}
        </div>
      )}

      {/* Fatigue History */}
      {showFatigueHistory && (
        <div className="space-y-2 pt-2 border-t border-slate-800">
          <div className="flex items-center justify-between">
            <div className="font-semibold text-sm flex items-center gap-2">
              <History className="w-4 h-4 text-amber-400" />
              <span>Histórico de Fadiga F(t) ({fatigueHistory.length} amostras)</span>
            </div>
            {fatigueTrend && (
              <div className="flex items-center gap-1 text-[10px]">
                {getTrendIcon(fatigueTrend.trend)}
                <span className={`font-mono ${fatigueTrend.trend === 'increasing' ? 'text-rose-400' : fatigueTrend.trend === 'decreasing' ? 'text-emerald-400' : 'text-slate-400'}`}>
                  {fatigueTrend.trend} ({fatigueTrend.slope > 0 ? '+' : ''}{fatigueTrend.slope.toFixed(4)})
                </span>
                <span className="text-slate-500">| F:{fatigueTrend.current_fatigue.toFixed(2)}</span>
              </div>
            )}
          </div>
          <div className="max-h-48 overflow-y-auto space-y-1">
            {fatigueHistory.slice(-20).reverse().map((item, idx) => (
              <div key={idx} className="flex items-center justify-between text-[10px] px-2 py-1 bg-slate-950/50 rounded">
                <span className="font-mono text-slate-400">
                  {new Date(item.timestamp * 1000).toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                </span>
                <div className="flex items-center gap-2">
                  <span className={`font-mono ${item.should_call ? 'text-amber-300' : 'text-slate-300'}`}>
                    F={item.fatigue.toFixed(2)}
                  </span>
                  <span className="text-slate-500">Ω={item.omega.toFixed(2)}</span>
                  {item.should_call && (
                    <span title="Pre-call fired">
                      <AlertTriangle className="w-2.5 h-2.5 text-amber-400" />
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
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