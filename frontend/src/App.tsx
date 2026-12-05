import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Bot,
  Cpu,
  Globe,
  Menu,
  MessageSquare,
  Network,
  Plus,
  Power,
  Sparkles,
} from 'lucide-react';
import { ChatPreRequestView } from './components/ChatPreRequestView';
import { NeuralMapView } from './components/NeuralMapView';
import { WebSearchPanel } from './components/WebSearchPanel';
import { AutonomyPanel } from './components/AutonomyPanel';
import { CognitiveRadar } from './components/CognitiveRadar';
import { PersonalityStateBar } from './components/PersonalityStateBar';
import { PersonalityPanel } from './components/PersonalityPanel';
import { LearningViewer } from './components/LearningViewer';
import { jardaApi } from './api';
import type { AllostaticState, GovernanceStatus, NetworkMode } from './types';

type ActiveTab = 'chat' | 'neural_map' | 'web' | 'autonomy' | 'radar' | 'personality' | 'learning';

const MENU_ITEMS: Array<{ id: ActiveTab; label: string; icon: typeof MessageSquare }> = [
  { id: 'chat', label: 'Chat', icon: MessageSquare },
  { id: 'neural_map', label: 'Mapa Neural', icon: Network },
  { id: 'web', label: 'Pesquisa Web', icon: Globe },
  { id: 'autonomy', label: 'Autonomia', icon: Bot },
  { id: 'radar', label: 'Radar & Alostase', icon: Activity },
  { id: 'personality', label: 'Personalidade', icon: Sparkles },
  { id: 'learning', label: 'Aprendizado', icon: Cpu },
];

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('chat');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [status, setStatus] = useState<GovernanceStatus | null>(null);
  const [allostasis, setAllostasis] = useState<AllostaticState | null>(null);
  const [chatResetSignal, setChatResetSignal] = useState(0);

  const refreshStatus = useCallback(() => {
    jardaApi.getStatus().then(setStatus).catch(console.error);
  }, []);

  useEffect(() => {
    refreshStatus();
    const timer = setInterval(refreshStatus, 15000);
    return () => clearInterval(timer);
  }, [refreshStatus]);

  async function handleToggleKillSwitch() {
    if (!status) return;
    await jardaApi.setKillSwitch(!status.kill_switch_active);
    refreshStatus();
  }

  async function handleNetworkModeChange(mode: NetworkMode) {
    await jardaApi.setNetworkMode(mode);
    refreshStatus();
  }

  async function handleOllamaModelChange(model: string) {
    await jardaApi.setOllamaModel(model);
    refreshStatus();
  }

  const ollamaOnline = Boolean(status?.ollama?.available);
  const ollamaModel = status?.ollama?.configured_model || 'qwen2.5-coder:7b';
  const modelOptions = Array.from(
    new Set(['qwen2.5-coder:7b', 'qwen3.5:4b', ollamaModel].filter(Boolean)),
  );

  return (
    <div className="h-screen flex bg-[#131314] text-slate-100 antialiased overflow-hidden">
      {/* Sidebar estilo Gemini */}
      <aside
        className={`${
          sidebarOpen ? 'w-64' : 'w-0 md:w-16'
        } bg-[#1e1f20] border-r border-white/10 flex flex-col shrink-0 transition-all duration-200 overflow-hidden`}
      >
        <div className="p-3 flex items-center justify-between">
          <button
            onClick={() => setSidebarOpen((v) => !v)}
            className="p-2 rounded-full hover:bg-white/10 text-slate-300 cursor-pointer"
            title="Alternar menu"
          >
            <Menu className="w-5 h-5" />
          </button>
          {sidebarOpen && (
            <span className="flex items-center gap-1.5 text-sm font-semibold text-white pr-2">
              <Sparkles className="w-4 h-4 text-sky-400" />
              Jarda
            </span>
          )}
        </div>

        <div className="px-3 pb-3">
          <button
            onClick={() => {
              setActiveTab('chat');
              setChatResetSignal((n) => n + 1);
            }}
            className="w-full flex items-center gap-2.5 px-3 py-2.5 rounded-full bg-[#282a2c] hover:bg-[#333537] text-sm text-slate-200 transition cursor-pointer"
            title="Nova Conversa"
          >
            <Plus className="w-4 h-4 shrink-0 text-sky-400" />
            {sidebarOpen && <span className="truncate">Nova conversa</span>}
          </button>
        </div>

        <nav className="flex-1 px-2 space-y-1 overflow-y-auto">
          {MENU_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-full text-sm transition cursor-pointer ${
                  isActive
                    ? 'bg-sky-500/15 text-sky-300 font-medium'
                    : 'text-slate-300 hover:bg-white/5 hover:text-white'
                }`}
                title={item.label}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {sidebarOpen && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        {sidebarOpen && (
          <div className="p-3 border-t border-white/10 space-y-2 text-xs">
            <div className="space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span className="flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-sky-400" />
                  <span>Modelo Ollama</span>
                </span>
                <span
                  className={`w-2 h-2 rounded-full ${ollamaOnline ? 'bg-emerald-400' : 'bg-rose-400'}`}
                  title={ollamaOnline ? 'Ollama ativo' : 'Ollama offline'}
                />
              </div>
              <select
                value={ollamaModel}
                onChange={(e) => handleOllamaModelChange(e.target.value)}
                className="w-full bg-[#131314] border border-white/10 rounded-xl px-2.5 py-1.5 text-xs text-slate-200 cursor-pointer focus:outline-none"
                title="Selecionar modelo Ollama ativo"
              >
                {modelOptions.map((m) => (
                  <option key={m} value={m}>
                    {m === 'qwen3.5:4b' ? 'Qwen3.5-4B (qwen3.5:4b)' : m === 'qwen2.5-coder:7b' ? 'Qwen2.5-Coder-7B' : m}
                  </option>
                ))}
              </select>
            </div>
            <button
              onClick={handleToggleKillSwitch}
              className={`w-full flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-xl border text-xs font-medium cursor-pointer transition ${
                status?.kill_switch_active
                  ? 'bg-rose-600/30 border-rose-500 text-rose-200'
                  : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
              }`}
            >
              <Power className="w-3.5 h-3.5" />
              {status?.kill_switch_active ? 'Kill Switch ATIVO' : 'Kill Switch Desligado'}
            </button>
          </div>
        )}
      </aside>

      {/* Área Principal */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 px-4 border-b border-white/10 flex items-center justify-between gap-3 bg-[#131314] shrink-0">
          <div className="flex items-center gap-2">
            {!sidebarOpen && (
              <button
                onClick={() => setSidebarOpen(true)}
                className="p-2 rounded-full hover:bg-white/10 text-slate-300 md:hidden cursor-pointer"
              >
                <Menu className="w-5 h-5" />
              </button>
            )}
            <span className="text-sm font-medium text-slate-200">
              {MENU_ITEMS.find((m) => m.id === activeTab)?.label ?? 'Jarda'}
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <select
              value={status?.network_mode ?? 'OFFLINE_STRICT'}
              onChange={(e) => handleNetworkModeChange(e.target.value as NetworkMode)}
              className="bg-[#1e1f20] border border-white/10 rounded-full px-3 py-1 text-xs text-slate-200 cursor-pointer focus:outline-none"
              title="Permissão de acesso à internet"
            >
              <option value="OFFLINE_STRICT">Rede: Offline Estrito</option>
              <option value="ON_DEMAND_APPROVAL">Rede: Aprovação Sob Demanda</option>
              <option value="ASSISTED_CONTINUOUS">Rede: Assistido Contínuo</option>
            </select>

            <div
              className={`hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] border ${
                ollamaOnline
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                  : 'bg-rose-500/10 border-rose-500/30 text-rose-300'
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${ollamaOnline ? 'bg-emerald-400' : 'bg-rose-400'}`} />
              <select
                value={ollamaModel}
                onChange={(e) => handleOllamaModelChange(e.target.value)}
                className="bg-transparent text-[11px] focus:outline-none cursor-pointer"
                title="Trocar modelo Ollama"
              >
                {modelOptions.map((m) => (
                  <option key={m} value={m} className="bg-[#1e1f20] text-slate-200">
                    Ollama: {m}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </header>

        <main className="flex-1 overflow-y-auto">
          {activeTab === 'chat' && (
            <div className="h-full">
              <ChatPreRequestView
                onAllostasisChange={setAllostasis}
                onDataMutated={refreshStatus}
                resetSignal={chatResetSignal}
                activeModel={ollamaModel}
              />
            </div>
          )}

          {activeTab === 'neural_map' && (
            <div className="p-4 sm:p-6 max-w-6xl mx-auto">
              <NeuralMapView />
            </div>
          )}

          {activeTab === 'web' && (
            <div className="p-4 sm:p-6 max-w-4xl mx-auto">
              <WebSearchPanel
                status={status}
                onSearchComplete={() => refreshStatus()}
                onStatusRefresh={refreshStatus}
              />
            </div>
          )}

          {activeTab === 'autonomy' && (
            <div className="p-4 sm:p-6 max-w-4xl mx-auto">
              <AutonomyPanel status={status} />
            </div>
          )}

          {activeTab === 'radar' && (
            <div className="p-4 sm:p-6 max-w-5xl mx-auto space-y-4">
              <PersonalityStateBar
                status={status}
                allostasis={allostasis}
                onToggleKillSwitch={handleToggleKillSwitch}
              />
              <CognitiveRadar
                roleMode="assistant"
                onAllostasisChange={setAllostasis}
                onNetworkModeChange={() => refreshStatus()}
              />
            </div>
          )}

          {activeTab === 'personality' && (
            <div className="p-4 sm:p-6 max-w-5xl mx-auto space-y-4">
              <PersonalityPanel />
            </div>
          )}

          {activeTab === 'learning' && (
            <div className="p-4 sm:p-6 max-w-7xl mx-auto space-y-4">
              <LearningViewer />
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
