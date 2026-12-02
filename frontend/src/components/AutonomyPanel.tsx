import { useEffect, useState } from 'react';
import {
  BrainCircuit,
  Play,
  Pause,
  Target,
  Zap,
  Search,
  Lightbulb,
  GitBranch,
  ChevronDown,
  ChevronUp,
  RefreshCw,
  Trash2,
  ThumbsUp,
  ThumbsDown,
  Loader2,
  AlertCircle,
  CheckCircle2,
  XCircle,
} from 'lucide-react';
import { jardaApi } from '../api';
import type { GovernanceStatus } from '../types';

interface AutonomousStatus {
  running: boolean;
  enabled: boolean;
  cycle_interval: number;
  max_actions_per_cycle: number;
  min_priority_threshold: number;
  web_search_auto_approve: boolean;
  recent_activity_count: number;
  last_activity: AutonomousActivity | null;
}

interface AutonomousActivity {
  timestamp: number;
  cycle_action: number;
  action: string;
  query?: string;
  neuron_id?: string;
  result: string;
  created_neurons?: string[];
  items_found?: number;
}

export function AutonomyPanel({ status }: { status: GovernanceStatus | null }) {
  const [autoStatus, setAutoStatus] = useState<AutonomousStatus | null>(null);
  const [activity, setActivity] = useState<AutonomousActivity[]>([]);
  const [loading, setLoading] = useState(false);
  const [expandedItems, setExpandedItems] = useState<Set<number>>(new Set());
  const [goalText, setGoalText] = useState('');
  const [error, setError] = useState<string | null>(null);

  const networkMode = status?.network_mode ?? 'OFFLINE_STRICT';
  const canRunAutonomous = networkMode === 'ASSISTED_CONTINUOUS';

  async function fetchStatus() {
    try {
      const res = await jardaApi.getAutonomyStatus();
      setAutoStatus(res);
    } catch (e) {
      console.error('Failed to fetch autonomy status:', e);
    }
  }

  async function fetchActivity() {
    try {
      const res = await jardaApi.getAutonomyActivity(50);
      setActivity(res.activity || []);
    } catch (e) {
      console.error('Failed to fetch autonomy activity:', e);
    }
  }

  async function handleStart() {
    setLoading(true);
    setError(null);
    try {
      const res = await jardaApi.startAutonomy(true);
      setAutoStatus(res.status);
      await fetchActivity();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro ao iniciar autonomia');
    } finally {
      setLoading(false);
    }
  }

  async function handleStop() {
    setLoading(true);
    setError(null);
    try {
      const res = await jardaApi.stopAutonomy();
      setAutoStatus(res.status);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro ao parar autonomia');
    } finally {
      setLoading(false);
    }
  }

  async function handleSetGoal() {
    if (!goalText.trim()) return;
    setLoading(true);
    setError(null);
    try {
      await jardaApi.setAutonomyGoal({ goal: goalText, priority: 0.7 });
      setGoalText('');
      await fetchActivity();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro ao definir objetivo');
    } finally {
      setLoading(false);
    }
  }

  async function handleFeedback(timestamp: number, utility: number) {
    try {
      await jardaApi.autonomyFeedback({ action_timestamp: timestamp, utility, note: 'User feedback' });
      await fetchActivity();
    } catch (e) {
      console.error('Feedback failed:', e);
    }
  }

  async function handleRefresh() {
    await fetchStatus();
    await fetchActivity();
  }

  useEffect(() => {
    fetchStatus();
    fetchActivity();
    const interval = setInterval(() => {
      fetchStatus();
      fetchActivity();
    }, 5000);
    return () => clearInterval(interval);
  }, []);

  const formatTime = (ts: number) => {
    const date = new Date(ts);
    return date.toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  };

  const getActionIcon = (action: string) => {
    switch (action) {
      case 'web_search': return <Search className="w-4 h-4 text-sky-400" />;
      case 'synthesize': return <Lightbulb className="w-4 h-4 text-amber-400" />;
      default: return <Zap className="w-4 h-4 text-cyan-400" />;
    }
  };

  const getResultColor = (result: string) => {
    if (result === 'success') return 'text-emerald-300';
    if (result === 'no_candidates') return 'text-amber-300';
    return 'text-rose-300';
  };

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4 h-full overflow-y-auto">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <BrainCircuit className="w-4 h-4 text-cyan-400" />
          <span>Autonomia Cognitiva</span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            onClick={handleRefresh}
            disabled={loading}
            className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[11px] cursor-pointer"
            title="Atualizar"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
          <span className={`text-[10px] px-2 py-0.5 rounded-full ${
            autoStatus?.running ? 'bg-emerald-950 text-emerald-300 border border-emerald-800' :
            autoStatus?.enabled ? 'bg-amber-950 text-amber-300 border border-amber-800' :
            'bg-slate-800 text-slate-400'
          }`}>
            {autoStatus?.running ? 'RODANDO' : autoStatus?.enabled ? 'PRONTO' : 'DESATIVADO'}
          </span>
        </div>
      </div>

      {error && (
        <div className="p-2 rounded bg-rose-950/30 border border-rose-700/50 text-rose-300 text-xs">
          <AlertCircle className="w-3 h-3 inline" /> {error}
        </div>
      )}

      {!canRunAutonomous && autoStatus?.enabled && (
        <div className="p-3 rounded bg-amber-950/30 border border-amber-700/50 text-amber-300 text-xs space-y-1">
          <div className="flex items-center gap-2">
            <AlertCircle className="w-4 h-4" />
            <span>Modo de rede <strong>{networkMode}</strong> não permite autonomia total.</span>
          </div>
          <p>Vá em <strong>Governança → Modo de Rede</strong> e selecione <code>ASSISTED_CONTINUOUS</code> para habilitar.</p>
        </div>
      )}

      {/* Controles Principais */}
      <div className="flex flex-wrap gap-2">
        <button
          onClick={handleStart}
          disabled={loading || autoStatus?.running || !canRunAutonomous}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 disabled:cursor-not-allowed text-white text-sm font-medium cursor-pointer"
        >
          <Play className="w-4 h-4" />
          <span>Iniciar Loop</span>
        </button>
        <button
          onClick={handleStop}
          disabled={loading || !autoStatus?.running}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-40 disabled:cursor-not-allowed text-white text-sm font-medium cursor-pointer"
        >
          <Pause className="w-4 h-4" />
          <span>Parar Loop</span>
        </button>
      </div>

      {/* Definir Objetivo */}
      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex items-center gap-2">
        <Target className="w-4 h-4 text-sky-400" />
        <input
          value={goalText}
          onChange={(e) => setGoalText(e.target.value)}
          onKeyPress={(e) => e.key === 'Enter' && handleSetGoal()}
          placeholder="Defina um objetivo para o agente autônomo (ex: 'pesquisar arquitetura RAG')..."
          className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100"
          disabled={!autoStatus?.running}
        />
        <button
          onClick={handleSetGoal}
          disabled={!goalText.trim() || loading || !autoStatus?.running}
          className="px-3 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-white text-sm font-medium cursor-pointer"
        >
          {loading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Enviar</span>
            </>
          ) : (
            <span>Enviar</span>
          )}
        </button>
      </div>

      {/* Status Detalhado */}
      {autoStatus && (
        <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
          <div className="font-semibold text-sm text-slate-300">Parâmetros do Loop</div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-400">Intervalo</span>
              <span className="font-mono text-slate-200">{autoStatus.cycle_interval}s</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Máx. Ações/Ciclo</span>
              <span className="font-mono text-slate-200">{autoStatus.max_actions_per_cycle}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Limiar Prioridade</span>
              <span className="font-mono text-slate-200">{autoStatus.min_priority_threshold}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Web Auto-Aprova</span>
              <span className={`font-mono ${autoStatus.web_search_auto_approve ? 'text-emerald-300' : 'text-rose-300'}`}>
                {autoStatus.web_search_auto_approve ? 'SIM' : 'NÃO'}
              </span>
            </div>
            <div className="flex justify-between col-span-2">
              <span className="text-slate-400">Atividades Recentes</span>
              <span className="font-mono text-slate-200">{autoStatus.recent_activity_count}</span>
            </div>
          </div>
        </div>
      )}

      {/* Última Atividade */}
      {autoStatus?.last_activity && (
        <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5">
          <div className="font-semibold text-sm text-slate-300 flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5 text-amber-400" />
            <span>Última Ação</span>
            <span className="text-[10px] text-slate-500">({formatTime(autoStatus.last_activity.timestamp)})</span>
          </div>
          <div className="flex items-center gap-2 text-xs">
            {getActionIcon(autoStatus.last_activity.action)}
            <span className="text-slate-200">
              <strong>{autoStatus.last_activity.action === 'web_search' ? 'Busca Web' : 'Síntese Local'}</strong>
              {autoStatus.last_activity.query && ` — "${autoStatus.last_activity.query.slice(0, 50)}..."`}
            </span>
            <span className={getResultColor(autoStatus.last_activity.result)} font-mono>
              {autoStatus.last_activity.result}
            </span>
            {autoStatus.last_activity.created_neurons && (
              <span className="text-slate-400 font-mono">
                +{autoStatus.last_activity.created_neurons.length} neurônios
              </span>
            )}
          </div>
        </div>
      )}

      {/* Feed de Atividade */}
      <div className="space-y-2 pt-2 border-t border-slate-800">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <GitBranch className="w-4 h-4 text-emerald-400" />
            <span>Feed de Atividade Autônoma</span>
          </div>
          {activity.length > 0 && (
            <span className="text-[10px] text-slate-500">{activity.length} ações registradas</span>
          )}
        </div>

        {activity.length === 0 ? (
          <div className="text-center py-6 text-slate-500 space-y-2">
            <BrainCircuit className="w-8 h-8 text-cyan-400 mx-auto opacity-50" />
            <p className="text-sm font-medium text-slate-300">Nenhuma atividade autônoma ainda</p>
            <p className="text-xs leading-relaxed">
              Inicie o loop e defina objetivos para ver o agente agir sozinho.
            </p>
          </div>
        ) : (
          <div className="space-y-1.5 max-h-80 overflow-y-auto">
            {activity.slice().reverse().map((act, idx) => {
              const realIdx = activity.length - 1 - idx;
              const isExpanded = expandedItems.has(realIdx);
              return (
                <div
                  key={act.timestamp}
                  className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-xs space-y-1.5"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-1.5">
                      {getActionIcon(act.action)}
                      <span className="font-medium text-slate-200">
                        {act.action === 'web_search' ? 'Busca Web' : 'Síntese Local'}
                      </span>
                      <span className={`font-mono ${getResultColor(act.result)}`}>
                        {act.result}
                      </span>
                      <span className="text-slate-500 font-mono">{formatTime(act.timestamp)}</span>
                    </div>
                    <button
                      onClick={() => setExpandedItems(prev => {
                        const next = new Set(prev);
                        if (next.has(realIdx)) next.delete(realIdx);
                        else next.add(realIdx);
                        return next;
                      })}
                      className="p-0.5 text-slate-400 hover:text-slate-200"
                    >
                      {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                    </button>
                  </div>

                  {act.query && (
                    <div className="pl-6 text-slate-300 text-[11px]">
                      Consulta: <span className="font-mono text-cyan-300">"{act.query.slice(0, 80)}"</span>
                    </div>
                  )}

                  {isExpanded && (
                    <div className="pl-6 space-y-1 border-l border-slate-700/50 ml-2">
                      {act.neuron_id && (
                        <div className="text-[10px] text-slate-400">
                          Neurônio gatilho: <code className="text-slate-300">{act.neuron_id}</code>
                        </div>
                      )}
                      {act.created_neurons && act.created_neurons.length > 0 && (
                        <div className="text-[10px] text-emerald-300">
                          Neurônios criados:
                          <ul className="ml-2 space-y-0.5">
                            {act.created_neurons.map((nid, i) => (
                              <li key={i}><code>{nid}</code></li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {act.items_found !== undefined && (
                        <div className="text-[10px] text-slate-400">
                          Resultados encontrados: {act.items_found}
                        </div>
                      )}
                      <div className="flex gap-1.5 pt-1">
                        <button
                          onClick={() => handleFeedback(act.timestamp, 1.0)}
                          className="px-2 py-0.5 rounded text-[10px] bg-emerald-900/50 hover:bg-emerald-900 text-emerald-200 border border-emerald-700 cursor-pointer"
                          title="Útil (reforça conexões)"
                        >
                          <ThumbsUp className="w-3 h-3 inline" /> Útil
                        </button>
                        <button
                          onClick={() => handleFeedback(act.timestamp, -0.5)}
                          className="px-2 py-0.5 rounded text-[10px] bg-rose-900/50 hover:bg-rose-900 text-rose-200 border border-rose-700 cursor-pointer"
                          title="Não útil (enfraquece conexões)"
                        >
                          <ThumbsDown className="w-3 h-3 inline" /> Inútil
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}