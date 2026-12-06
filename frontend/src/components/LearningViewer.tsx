import { useEffect, useState } from 'react';
import { 
  Zap, Link, ChevronRight, Brain, Search, 
  TrendingUp, TrendingDown, Minus, Eye, EyeOff,
  Settings, Play, Pause, RefreshCw, Filter
} from 'lucide-react';
import { jardaApi } from '../api';

interface Synapse {
  source: string;
  target: string;
  weight: number;
  type: string;
  utility: number;
  updates: number;
}

interface LearningGraph {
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
}

interface LearningEvent {
  source: string;
  targets: string[];
  feedback: number;
  utility: number;
  timestamp: string;
}

export function LearningViewer() {
  const [graph, setGraph] = useState<LearningGraph | null>(null);
  const [events, setEvents] = useState<LearningEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<'all' | 'positive' | 'negative' | 'preference'>('all');
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [selectedNeuron, setSelectedNeuron] = useState<string | null>(null);

  useEffect(() => {
    const fetchGraph = async () => {
      try {
        const data = await jardaApi.getLearningGraph();
        setGraph(data);
      } catch (e) {
        console.error('Failed to fetch learning graph:', e);
      }
    };

    fetchGraph();
    if (autoRefresh) {
      const interval = setInterval(fetchGraph, 15000);
      return () => clearInterval(interval);
    }
  }, [autoRefresh]);

  // Filter synapses based on selection
  const filteredSynapses = graph?.synapses?.filter(s => {
    if (filter === 'positive') return s.utility > 0;
    if (filter === 'negative') return s.utility < 0;
    if (filter === 'preference') return s.type === 'PREFERENCIA' || s.target.includes('PREF_');
    return true;
  }) || [];

  // Get top learning events from recent activity
  const recentEvents = events.slice(-20).reverse();

  // Neuron types color mapping
  const typeColors: Record<string, { icon: string; color: string; bg: string }> = {
    INPUT: { icon: '📥', color: 'text-cyan-400', bg: 'bg-cyan-950/30 border-cyan-800/30' },
    MEMORY: { icon: '🧠', color: 'text-emerald-400', bg: 'bg-emerald-950/30 border-emerald-800/30' },
    PREFERENCIA: { icon: '⭐', color: 'text-amber-400', bg: 'bg-amber-950/30 border-amber-800/30' },
    OUTPUT: { icon: '📤', color: 'text-violet-400', bg: 'bg-violet-950/30 border-violet-800/30' },
    INHIBITORY: { icon: '🚫', color: 'text-rose-400', bg: 'bg-rose-950/30 border-rose-800/30' },
    DEFAULT: { icon: '⚡', color: 'text-slate-400', bg: 'bg-slate-800/30 border-slate-700/30' },
  };

  if (loading) {
    return (
      <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Brain className="w-4 h-4 text-emerald-400" />
          <span>Grafo de Aprendizado Neural</span>
        </div>
        <div className="text-slate-500 text-sm">Carregando grafo...</div>
      </div>
    );
  }

  if (!graph) {
    return (
      <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Brain className="w-4 h-4 text-emerald-400" />
          <span>Grafo de Aprendizado Neural</span>
        </div>
        <div className="text-slate-500 text-sm">Não disponível</div>
      </div>
    );
  }

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4">
      {/* Header with controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Brain className="w-4 h-4 text-emerald-400" />
          <span>Grafo de Aprendizado Neural</span>
        </div>
        <div className="flex items-center gap-2">
          {/* Filter */}
          <select 
            value={filter} 
            onChange={(e) => setFilter(e.target.value as typeof filter)}
            className="bg-slate-800 border border-slate-700 rounded px-2 py-1 text-xs text-slate-100 focus:outline-none focus:border-cyan-400"
          >
            <option value="all">Todas</option>
            <option value="positive">Reforço (+)</option>
            <option value="negative">Inibição (-)</option>
            <option value="preference">Preferências ⭐</option>
          </select>
          
          {/* Auto refresh toggle */}
          <label className="flex items-center gap-1 text-xs text-slate-400 cursor-pointer">
            <input 
              type="checkbox" 
              checked={autoRefresh} 
              onChange={(e) => setAutoRefresh(e.target.checked)}
              className="w-3 h-3 accent-cyan-400"
            />
            Auto (15s)
          </label>
          
          <button 
            onClick={() => { 
              setLoading(true); 
              setTimeout(() => setLoading(false), 500);
              // Trigger refresh
            }}
            className="p-1.5 rounded bg-slate-800 border border-slate-700 hover:border-cyan-400 hover:bg-slate-700 text-slate-300 transition-colors"
            title="Atualizar agora"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
          
          <button 
                      onClick={() => jardaApi.triggerLearning('test_neuron', ['target1', 'target2'], 'positive', 0.8)}
            className="px-2 py-1 text-[10px] rounded bg-emerald-950/50 border border-emerald-800/50 text-emerald-300 hover:bg-emerald-950 hover:border-emerald-700 transition-colors"
            title="Disparar aprendizado teste"
          >
            <Play className="w-3 h-3 inline mr-1" /> Testar
          </button>
        </div>
      </div>

      {/* Stats Overview */}
      <div className="grid grid-cols-4 gap-3 p-3 rounded-lg bg-slate-950/50 border border-slate-800/50">
        <div className="text-center">
          <div className="text-2xl font-bold text-emerald-400">{graph.stats.total_neurons}</div>
          <div className="text-[10px] text-slate-400">Neurônios</div>
        </div>
        <div className="text-center">
          <div className="text-2xl font-bold text-cyan-400">{graph.stats.total_synapses}</div>
          <div className="text-[10px] text-slate-400">Sinapses</div>
        </div>
        <div className="text-center">
          <div className="text-2xl font-bold text-amber-400">{graph.stats.avg_weight.toFixed(3)}</div>
          <div className="text-[10px] text-slate-400">Peso Médio</div>
        </div>
        <div className="text-center">
          <div className="text-2xl font-bold text-violet-400">{graph.stats.learning_events}</div>
          <div className="text-[10px] text-slate-400">Eventos</div>
        </div>
      </div>

      {/* Visual Graph Representation */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <span className="font-semibold text-sm">Conexões ({filteredSynapses.length} / {graph.stats.total_synapses})</span>
          <div className="flex items-center gap-2 text-[11px] text-slate-400">
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-emerald-400" /> Reforço</span>
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-rose-400" /> Inibição</span>
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-amber-400" /> Preferência</span>
          </div>
        </div>
        
        <div className="max-h-96 overflow-y-auto space-y-1">
          {filteredSynapses.length === 0 ? (
            <div className="text-center py-8 text-slate-500 text-sm">
              {filter !== 'all' ? 'Nenhuma sinapse com este filtro' : 'Nenhuma sinapse formada ainda'}
            </div>
          ) : (
            filteredSynapses
              .sort((a, b) => Math.abs(b.utility) - Math.abs(a.utility))
              .slice(0, 50)
              .map((synapse, idx) => {
                const sourceNeuron = graph.neurons.find(n => n.id === synapse.source);
                const targetNeuron = graph.neurons.find(n => n.id === synapse.target);
                const sourceType = sourceNeuron?.type || 'DEFAULT';
                const targetType = targetNeuron?.type || 'DEFAULT';
                const sColor = typeColors[sourceType] || typeColors.DEFAULT;
                const tColor = typeColors[targetType] || typeColors.DEFAULT;
                const isPositive = synapse.utility > 0;
                const isPreference = synapse.type === 'PREFERENCIA' || synapse.target.includes('PREF_');

                return (
                  <div 
                    key={`${synapse.source}-${synapse.target}-${idx}`}
                    className={`p-2 rounded bg-slate-950/50 border transition-all hover:border-slate-700 ${
                      isPreference ? 'border-amber-800/50 bg-amber-950/10' : 
                      isPositive ? 'border-emerald-800/30' : 'border-rose-800/30'
                    }`}
                  >
                    <div className="flex items-center gap-2 text-[11px]">
                      {/* Source */}
                      <div className="flex items-center gap-1.5 flex-1 min-w-0" 
                           onClick={() => setSelectedNeuron(selectedNeuron === synapse.source ? null : synapse.source)}
                           title={sourceNeuron ? `Valência: ${sourceNeuron.valence.toFixed(2)}, Ativação: ${sourceNeuron.activation.toFixed(2)}` : ''}>
                        <span className={sColor.color}>{sColor.icon}</span>
                        <span className="font-mono text-slate-100 truncate max-w-[120px]">{synapse.source}</span>
                        <span className={`px-1.5 py-0.5 rounded text-[9px] font-medium ${sColor.bg}`}>
                          {sourceType}
                        </span>
                      </div>
                      
                      {/* Connection */}
                      <div className="flex items-center gap-2 mx-1">
                        <div className="flex-1 h-1.5 rounded-full relative overflow-hidden bg-slate-800" style={{ minWidth: '80px' }}>
                          <div className="absolute top-0 left-0 h-full rounded-full transition-all duration-500" 
                               style={{ 
                                 width: `${Math.min(Math.abs(synapse.weight) * 100, 100)}%`,
                                 background: isPositive 
                                   ? 'linear-gradient(90deg, #22c55e, #16a34a)' 
                                   : 'linear-gradient(90deg, #f43f5e, #e11d48)'
                               }} />
                          {isPreference && (
                            <div className="absolute top-0 left-0 right-0 bottom-0 bg-gradient-to-r from-transparent via-amber-400/30 to-transparent animate-pulse" />
                          )}
                        </div>
                        <span className={`font-mono text-[10px] w-10 ${isPositive ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {synapse.weight.toFixed(3)}
                        </span>
                        <span className={`font-mono text-[10px] w-12 ${isPositive ? 'text-emerald-300' : 'text-rose-300'}`}>
                          {isPositive ? '▲' : '▼'} {Math.abs(synapse.utility).toFixed(3)}
                        </span>
                        <span className="text-slate-500 text-[10px] w-16 text-right">upd: {synapse.updates}</span>
                      </div>
                      
                      {/* Target */}
                      <div className="flex items-center gap-1.5 flex-1 min-w-0"
                           onClick={() => setSelectedNeuron(selectedNeuron === synapse.target ? null : synapse.target)}
                           title={targetNeuron ? `Valência: ${targetNeuron.valence.toFixed(2)}, Ativação: ${targetNeuron.activation.toFixed(2)}` : ''}>
                        <ChevronRight className="text-slate-500" />
                        <span className={tColor.color}>{tColor.icon}</span>
                        <span className="font-mono text-slate-100 truncate max-w-[120px]">{synapse.target}</span>
                        <span className={`px-1.5 py-0.5 rounded text-[9px] font-medium ${tColor.bg}`}>
                          {targetType}
                        </span>
                      </div>
                    </div>
                    
                    {/* Selected neuron details */}
                    {(selectedNeuron === synapse.source || selectedNeuron === synapse.target) && (
                      <div className="mt-2 pt-2 border-t border-slate-700/50 text-[10px] text-slate-400 space-y-1">
                        {sourceNeuron && selectedNeuron === synapse.source && (
                          <div className="grid grid-cols-4 gap-2">
                            <span>Valência: <span className="text-slate-200 font-mono">{sourceNeuron.valence.toFixed(3)}</span></span>
                            <span>Ativação: <span className="text-slate-200 font-mono">{sourceNeuron.activation.toFixed(3)}</span></span>
                            <span>Peso: <span className="text-slate-200 font-mono">{sourceNeuron.weight.toFixed(3)}</span></span>
                            <span>Conexões: <span className="text-slate-200 font-mono">{sourceNeuron.connections}</span></span>
                          </div>
                        )}
                        {targetNeuron && selectedNeuron === synapse.target && (
                          <div className="grid grid-cols-4 gap-2">
                            <span>Valência: <span className="text-slate-200 font-mono">{targetNeuron.valence.toFixed(3)}</span></span>
                            <span>Ativação: <span className="text-slate-200 font-mono">{targetNeuron.activation.toFixed(3)}</span></span>
                            <span>Peso: <span className="text-slate-200 font-mono">{targetNeuron.weight.toFixed(3)}</span></span>
                            <span>Conexões: <span className="text-slate-200 font-mono">{targetNeuron.connections}</span></span>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })
          )}
        </div>
      </div>

      {/* Neurons List */}
      <div className="space-y-2 pt-3 border-t border-slate-800">
        <div className="font-semibold text-sm flex items-center gap-2">
          <Search className="w-4 h-4 text-cyan-400" />
          <span>Neurônios ({graph.stats.total_neurons})</span>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 max-h-64 overflow-y-auto">
          {graph.neurons
            .sort((a, b) => b.connections - a.connections)
            .slice(0, 20)
            .map(neuron => {
              const tColor = typeColors[neuron.type] || typeColors.DEFAULT;
              const isSelected = selectedNeuron === neuron.id;
              
              return (
                <div 
                  key={neuron.id}
                  onClick={() => setSelectedNeuron(isSelected ? null : neuron.id)}
                  className={`p-2 rounded cursor-pointer transition-all text-[11px] ${
                    isSelected 
                      ? 'bg-cyan-950/30 border-cyan-800/50 ring-1 ring-cyan-800/50' 
                      : 'bg-slate-950/50 border-slate-800/50 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center gap-1 mb-1">
                    <span className={tColor.color}>{tColor.icon}</span>
                    <span className="font-mono text-slate-100 truncate">{neuron.id}</span>
                  </div>
                  <div className="flex items-center gap-1 text-[10px] text-slate-400">
                    <span className={`px-1 py-0.5 rounded text-[9px] ${tColor.bg}`}>{neuron.type}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-1 mt-1 text-[10px]">
                    <span>V: <span className="text-slate-200 font-mono">{neuron.valence.toFixed(2)}</span></span>
                    <span>A: <span className="text-slate-200 font-mono">{neuron.activation.toFixed(2)}</span></span>
                    <span>W: <span className="text-slate-200 font-mono">{neuron.weight.toFixed(2)}</span></span>
                    <span>C: <span className="text-slate-200 font-mono">{neuron.connections}</span></span>
                  </div>
                </div>
              );
            })}
        </div>
      </div>

      {/* Learning Rules Explanation */}
      <div className="space-y-2 pt-3 border-t border-slate-800">
        <div className="font-semibold text-sm flex items-center gap-2">
          <Settings className="w-4 h-4 text-cyan-400" />
          <span>Regras de Aprendizado (Hebbiano com Feedback)</span>
        </div>
        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <div className="p-2 rounded bg-emerald-950/30 border border-emerald-800/30">
            <span className="font-medium text-emerald-300">Reforço Positivo</span>
            <div className="text-slate-400 mt-1">Δw = η_syn × utility × 0.5 (utility &gt; 0)</div>
            <div className="text-[10px] text-slate-500 mt-1">Feedback bom fortalece sinapse</div>
          </div>
          <div className="p-2 rounded bg-rose-950/30 border border-rose-800/30">
            <span className="font-medium text-rose-300">Inibição Negativa</span>
            <div className="text-slate-400 mt-1">Δw = -η_syn × |utility| × 0.3 (utility &lt; 0)</div>
            <div className="text-[10px] text-slate-500 mt-1">Feedback ruim enfraquece sinapse</div>
          </div>
          <div className="p-2 rounded bg-amber-950/30 border border-amber-800/30">
            <span className="font-medium text-amber-300">Neurônio Preferência</span>
            <div className="text-slate-400 mt-1">Criado quando tópico aparece 3+ vezes com engajamento &gt; 0.5</div>
            <div className="text-[10px] text-slate-500 mt-1">Conecta a neurônios relacionados</div>
          </div>
          <div className="p-2 rounded bg-slate-950/50 border border-slate-700/50">
            <span className="font-medium text-cyan-300">Limites</span>
            <div className="text-slate-400 mt-1">w ∈ [w_min, w_max] = [-0.5, 1.0]</div>
            <div className="text-[10px] text-slate-500 mt-1">Pesos limitados biologicamente</div>
          </div>
        </div>
      </div>
    </div>
  );
}