import React, { useState, useEffect } from 'react';
import { ChatPreRequestView } from './components/ChatPreRequestView';
import { PersonalityStateBar } from './components/PersonalityStateBar';
import { CognitiveRadar } from './components/CognitiveRadar';
import { PreCallBanner } from './components/PreCallBanner';
import { WebSearchPanel } from './components/WebSearchPanel';
import { AutonomyPanel } from './components/AutonomyPanel';
import { jardaApi } from './api';
import type { AllostaticState, GovernanceStatus, ChatResponse, AgentRole } from './types';

function App() {
  const [status, setStatus] = useState<GovernanceStatus | null>(null);
  const [allostasis, setAllostasis] = useState<AllostaticState | null>(null);
  const [pendingPreCall, setPendingPreCall] = useState<ChatResponse | null>(null);
  const [customCalibration, setCustomCalibration] = useState('');
  const [roleMode, setRoleMode] = useState<AgentRole>('assistant');
  const [networkMode, setNetworkMode] = useState<string>('OFFLINE_STRICT');

  useEffect(() => {
    jardaApi.getStatus().then(setStatus).catch(console.error);
    jardaApi.getGraph().then(data => {
      if (data.network_mode) setNetworkMode(data.network_mode);
    }).catch(console.error);
  }, []);

  const handlePreCallResolution = (resolution: string) => {
    setPendingPreCall(null);
  };

  const handlePreCallCancel = () => {
    setPendingPreCall(null);
  };

  const handleSearchComplete = (results: Array<{ title: string; url: string; untrusted_excerpt: string }>) => {
    console.log('Search completed:', results);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 antialiased">
      <PersonalityStateBar
        status={status}
        allostasis={allostasis}
        onToggleKillSwitch={() => jardaApi.setKillSwitch(!status?.kill_switch_active)}
      />

      <div className="flex-1 flex overflow-hidden">
        <aside className="w-80 bg-slate-900 border-r border-slate-800 flex flex-col shrink-0">
          <div className="p-4 border-b border-slate-800">
            <h2 className="font-semibold text-slate-300">Cognitive Radar</h2>
            <p className="text-xs text-slate-500 mt-1">{'Loop pré-requisição (t < t_req)'}</p>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            <CognitiveRadar
              roleMode={roleMode}
              onAllostasisChange={setAllostasis}
              onNetworkModeChange={setNetworkMode}
            />
          </div>
        </aside>

        <main className="flex-1 flex flex-col bg-slate-950 relative">
          <div className="flex-1 overflow-y-auto p-6 space-y-4">
            <ChatPreRequestView
              onAllostasisChange={setAllostasis}
              onDataMutated={() => jardaApi.getGraph().then(() => {}).catch(console.error)}
            />
          </div>

          <div className="border-t border-slate-800 p-4 bg-slate-950 space-y-4">
            {pendingPreCall && (
              <PreCallBanner
                response={pendingPreCall}
                onResolve={(res) => {
                  jardaApi.sendChat({
                    message: pendingPreCall.reply, // This should be the original user text
                    role_mode: roleMode,
                    pre_call_resolution: res,
                    bypass_pre_call: true,
                  }).then(res => {
                    setAllostasis(res.allostasis);
                    setPendingPreCall(null);
                  }).catch(console.error);
                }}
                onCancel={() => setPendingPreCall(null)}
                customCalibration={customCalibration}
                setCustomCalibration={setCustomCalibration}
              />
            )}
            <WebSearchPanel
              status={status}
              onSearchComplete={(results) => console.log('Search completed:', results)}
            />
            <AutonomyPanel status={status} />
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;