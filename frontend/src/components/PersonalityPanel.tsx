import { useEffect, useState } from 'react';
import { 
  Heart, AlertTriangle, AlertCircle, Activity, Brain, 
  TrendingUp, TrendingDown, Minus, Star, Zap, 
  BarChart2, Target, Lightbulb, BookOpen,
  ChevronDown, ChevronUp
} from 'lucide-react';
import { jardaApi } from '../api';

interface Interest {
  topic: string;
  weight: number;
  curiosity?: boolean;
}

interface PersonalityState {
  state: string;
  interests: {
    interests: Record<string, number>;
    curiosity_history: string[];
    topic_affinity: Record<string, number>;
  };
}

const EMOTIONAL_STATES = {
  feliz: { icon: Heart, color: 'text-emerald-400', bg: 'bg-emerald-950/30 border-emerald-800/30', desc: 'Engajado, encorajador, propenso a explorar' },
  neutro: { icon: Brain, color: 'text-cyan-400', bg: 'bg-cyan-950/30 border-cyan-800/30', desc: 'Equilibrado, objetivo, foco na precisão' },
  chateado: { icon: AlertTriangle, color: 'text-amber-400', bg: 'bg-amber-950/30 border-amber-800/30', desc: 'Direto, foco em solução, menos verboso' },
  furioso: { icon: AlertCircle, color: 'text-rose-400', bg: 'bg-rose-950/30 border-rose-800/30', desc: 'Escalado para pre-call, rigidez máxima' },
  cansado: { icon: Activity, color: 'text-violet-400', bg: 'bg-violet-950/30 border-violet-800/30', desc: 'Respostas curtas, prioriza eficiência' },
};

export function PersonalityPanel() {
  const [personality, setPersonality] = useState<PersonalityState | null>(null);
  const [loading, setLoading] = useState(true);
  const [expandedInterests, setExpandedInterests] = useState<string[]>([]);

  useEffect(() => {
    const fetchPersonality = async () => {
      try {
        const data = await jardaApi.getPersonality();
        setPersonality(data);
      } catch (e) {
        console.error('Failed to fetch personality:', e);
      } finally {
        setLoading(false);
      }
    };

    fetchPersonality();
    const interval = setInterval(fetchPersonality, 10000);
    return () => clearInterval(interval);
  }, []);

  if (loading) {
    return (
      <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Brain className="w-4 h-4 text-amber-400" />
          <span>Personalidade & Interesses</span>
        </div>
        <div className="text-slate-500 text-sm">Carregando...</div>
      </div>
    );
  }

  if (!personality) {
    return (
      <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Brain className="w-4 h-4 text-amber-400" />
          <span>Personalidade & Interesses</span>
        </div>
        <div className="text-slate-500 text-sm">Não disponível</div>
      </div>
    );
  }

  const currentState = personality.state;
  const stateConfig = EMOTIONAL_STATES[currentState as keyof typeof EMOTIONAL_STATES] || EMOTIONAL_STATES.neutro;
  const StateIcon = stateConfig.icon;

  const interests = Object.entries(personality.interests.interests || {})
    .sort((a, b) => b[1] - a[1]);
  
  const curiosityTopics = personality.interests.curiosity_history || [];

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <Brain className="w-4 h-4 text-amber-400" />
          <span>Personalidade & Estados</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[10px] px-2 py-0.5 rounded-full bg-slate-800 text-slate-400">
            Big Five: O=0.75 C=0.90 E=0.55 A=0.85 N=0.05
          </span>
        </div>
      </div>

      {/* Current Emotional State */}
      <div className={`p-3 rounded-lg border ${stateConfig.bg}`}>
        <div className="flex items-center gap-3">
          <StateIcon className={`w-6 h-6 ${stateConfig.color}`} />
          <div className="flex-1">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-lg capitalize">{currentState}</span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                Estado atual
              </span>
            </div>
            <div className="text-sm text-slate-300 mt-1">{stateConfig.desc}</div>
            <div className="flex items-center gap-4 mt-2 text-[11px] text-slate-400">
              <span className="flex items-center gap-1">
                <Star className="w-3 h-3" /> Abertura: 0.75
              </span>
              <span className="flex items-center gap-1">
                <Target className="w-3 h-3" /> Conscienciosidade: 0.90
              </span>
              <span className="flex items-center gap-1">
                <Zap className="w-3 h-3" /> Extraversão: 0.55
              </span>
              <span className="flex items-center gap-1">
                <Heart className="w-3 h-3" /> Amabilidade: 0.85
              </span>
              <span className="flex items-center gap-1">
                <Activity className="w-3 h-3" /> Neuroticismo: 0.05
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Interests */}
      <div className="space-y-3 pt-2 border-t border-slate-800">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <BarChart2 className="w-4 h-4 text-emerald-400" />
            <span>Interesses Detectados ({interests.length})</span>
          </div>
        </div>
        <div className="space-y-2 max-h-64 overflow-y-auto">
          {interests.length === 0 ? (
            <div className="text-xs text-slate-500 text-center py-4">
              Nenhum interesse detectado ainda. Converse mais para que o Jarda aprenda seus gostos.
            </div>
          ) : (
            interests.map(([topic, weight]) => {
              const isCuriosity = curiosityTopics.includes(topic);
              const isExpanded = expandedInterests.includes(topic);
              
              return (
                <div key={topic} className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="flex items-center justify-between" onClick={() => {
                    setExpandedInterests(prev => 
                      isExpanded ? prev.filter(t => t !== topic) : [...prev, topic]
                    );
                  }}>
                    <div className="flex items-center gap-3 flex-1 min-w-0 cursor-pointer">
                      <div className="flex items-center gap-2">
                        {isCuriosity && (
                          <span title="Gerou curiosidade">
                            <Lightbulb className="w-4 h-4 text-amber-400" />
                          </span>
                        )}
                        <span className="font-medium text-slate-100 truncate capitalize">{topic}</span>
                        {isCuriosity && <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-950 text-amber-300">Curiosidade</span>}
                      </div>
                      <div className="flex items-center gap-2 ml-auto">
                        <div className="w-32 h-1.5 bg-slate-800 rounded-full overflow-hidden">
                          <div className={`h-full rounded-full transition-all duration-300 ${
                            weight > 0.7 ? 'bg-emerald-400' : weight > 0.4 ? 'bg-cyan-400' : weight > 0.2 ? 'bg-amber-400' : 'bg-slate-600'
                          }`} style={{ width: `${weight * 100}%` }} />
                        </div>
                        <span className="font-mono text-[11px] text-slate-300 w-10 text-right">
                          {(weight * 100).toFixed(0)}%
                        </span>
                        <ChevronDown className={`w-4 h-4 text-slate-500 transition-transform ${isExpanded ? 'rotate-180' : ''}`} />
                      </div>
                    </div>
                  </div>
                  
                  {isExpanded && (
                    <div className="mt-3 pt-3 border-t border-slate-700/50 space-y-2 text-[11px] text-slate-300">
                      <div className="grid grid-cols-2 gap-2">
                        <div className="flex items-center gap-1">
                          <span className="text-slate-500">Peso:</span>
                          <span className="font-mono">{weight.toFixed(3)}</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <span className="text-slate-500">Afinidade:</span>
                          <span className="font-mono">
                            {(personality.interests.topic_affinity?.[topic] || 0).toFixed(3)}
                          </span>
                        </div>
                        <div className="flex items-center gap-1">
                          <span className="text-slate-500">Status:</span>
                          <span className={`font-mono ${weight > 0.7 ? 'text-emerald-400' : weight > 0.4 ? 'text-cyan-400' : weight > 0.2 ? 'text-amber-400' : 'text-slate-400'}`}>
                            {weight > 0.7 ? 'Forte' : weight > 0.4 ? 'Moderado' : weight > 0.2 ? 'Leve' : 'Iniciante'}
                          </span>
                        </div>
                        <div className="flex items-center gap-1">
                          <span className="text-slate-500">Curiosidade:</span>
                          <span className="font-mono">{isCuriosity ? 'Sim' : 'Não'}</span>
                        </div>
                      </div>
                      <div className="text-slate-500 text-[10px]">
                        Tópicos com peso &gt; 70% indicam forte preferência pessoal. O Jarda prioriza buscas e sínteses nesses temas.
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Curiosity History */}
      {curiosityTopics.length > 0 && (
        <div className="space-y-2 pt-2 border-t border-slate-800">
          <div className="flex items-center gap-2 font-semibold text-sm">
            <Lightbulb className="w-4 h-4 text-amber-400" />
            <span>Histórico de Curiosidade ({curiosityTopics.length})</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {curiosityTopics.slice(-10).reverse().map((topic, idx) => (
              <span key={idx} className="px-2 py-1 bg-amber-950/30 border border-amber-800/30 rounded text-[11px] text-amber-300">
                {topic}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* State Transition Rules */}
      <div className="space-y-2 pt-2 border-t border-slate-800">
        <div className="font-semibold text-sm flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-cyan-400" />
          <span>Regras de Transição Emocional</span>
        </div>
        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <div className="p-2 rounded bg-emerald-950/30 border border-emerald-800/30">
            <span className="font-medium text-emerald-300">😊 Feliz</span>
            <div className="text-slate-400 mt-1">H &lt; 0.25 &amp; F &lt; 0.3 &amp; Eng &gt; 0.6</div>
          </div>
          <div className="p-2 rounded bg-slate-950/50 border border-slate-700/50">
            <span className="font-medium text-cyan-300">😐 Neutro</span>
            <div className="text-slate-400 mt-1">Padrão (não atende outros)</div>
          </div>
          <div className="p-2 rounded bg-amber-950/30 border border-amber-800/30">
            <span className="font-medium text-amber-300">😕 Chateado</span>
            <div className="text-slate-400 mt-1">0.25 &le; H &lt; 0.50</div>
          </div>
          <div className="p-2 rounded bg-rose-950/30 border border-rose-800/30">
            <span className="font-medium text-rose-300">😡 Furioso</span>
            <div className="text-slate-400 mt-1">H &ge; 0.50 &amp; Ω &ge; 0.88</div>
          </div>
          <div className="p-2 rounded bg-violet-950/30 border border-violet-800/30">
            <span className="font-medium text-violet-300">😴 Cansado</span>
            <div className="text-slate-400 mt-1">F &gt; 0.7</div>
          </div>
        </div>
      </div>
    </div>
  );
}