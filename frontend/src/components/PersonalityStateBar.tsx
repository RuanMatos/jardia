import { Activity, ShieldAlert, Wifi, WifiOff } from 'lucide-react';
import type { AllostaticState, GovernanceStatus } from '../types';

interface Props {
  status: GovernanceStatus | null;
  allostasis: AllostaticState | null;
  onToggleKillSwitch: () => void;
}

export function PersonalityStateBar({ status, allostasis, onToggleKillSwitch }: Props) {
  const calm = allostasis?.calm ?? 0.9;
  const eng = allostasis?.engagement ?? 0.65;
  const rigor = allostasis?.rigor ?? 0.8;
  const tGen = allostasis?.t_gen ?? 0.65;
  const hostIn = allostasis?.hostility_in ?? 0.0;
  const isKilled = status?.kill_switch_active ?? false;
  const netMode = status?.network_mode ?? 'OFFLINE_STRICT';

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 bg-slate-900/90 border-b border-slate-800 text-xs">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2 font-semibold text-slate-100">
          <Activity className="w-4 h-4 text-cyan-400" />
          <span>Alostase S_int(t)</span>
        </div>
        <div className="flex items-center gap-2 bg-slate-950/70 px-2.5 py-1 rounded-md border border-slate-800">
          <span className="text-emerald-400">Calma {(calm * 100).toFixed(0)}%</span>
          <span className="text-slate-600">|</span>
          <span className="text-sky-400">Engajamento {(eng * 100).toFixed(0)}%</span>
          <span className="text-slate-600">|</span>
          <span className="text-amber-400">Rigor {(rigor * 100).toFixed(0)}%</span>
          <span className="text-slate-600">|</span>
          <span className="text-violet-300 font-mono">T_gen={tGen.toFixed(2)}</span>
          {hostIn > 0.05 && (
            <>
              <span className="text-slate-600">|</span>
              <span className="text-rose-400 font-mono">H_in={hostIn.toFixed(2)}</span>
            </>
          )}
        </div>
        <div className="hidden xl:flex items-center gap-1.5 text-slate-400 font-mono">
          <span>OCEAN:</span>
          <span className="px-1.5 py-0.5 rounded bg-slate-800">O=0.75</span>
          <span className="px-1.5 py-0.5 rounded bg-slate-800">C=0.90</span>
          <span className="px-1.5 py-0.5 rounded bg-slate-800">E=0.55</span>
          <span className="px-1.5 py-0.5 rounded bg-slate-800">A=0.85</span>
          <span className="px-1.5 py-0.5 rounded bg-slate-800">N=0.05</span>
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        <div
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md border font-medium ${
            netMode === 'OFFLINE_STRICT'
              ? 'bg-emerald-950/60 border-emerald-700/60 text-emerald-300'
              : netMode === 'ON_DEMAND_APPROVAL'
                ? 'bg-amber-950/60 border-amber-700/60 text-amber-300'
                : 'bg-sky-950/60 border-sky-700/60 text-sky-300'
          }`}
        >
          {netMode === 'OFFLINE_STRICT' ? <WifiOff className="w-3.5 h-3.5" /> : <Wifi className="w-3.5 h-3.5" />}
          <span>{netMode}</span>
        </div>

        {status && (
          <div className="hidden md:flex items-center gap-2 px-2.5 py-1 rounded-md bg-slate-950/70 border border-slate-800 text-slate-300">
            <span className={`w-2 h-2 rounded-full ${status.ollama.available ? 'bg-emerald-400' : 'bg-amber-400'}`} />
            <span>Ollama: {status.ollama.available ? status.ollama.configured_model : 'Offline/Fallback'}</span>
            <span className="text-slate-600">|</span>
            <span>L1 Hits: {status.l1_cache.hits}</span>
          </div>
        )}

        <button
          onClick={onToggleKillSwitch}
          className={`flex items-center gap-1.5 px-3 py-1 rounded-md font-semibold transition cursor-pointer ${
            isKilled
              ? 'bg-rose-600 text-white animate-pulse shadow-lg shadow-rose-900/40'
              : 'bg-slate-800 hover:bg-rose-950 text-rose-300 border border-rose-800/60'
          }`}
        >
          <ShieldAlert className="w-3.5 h-3.5" />
          <span>{isKilled ? 'KILL SWITCH ATIVO' : 'Kill Switch'}</span>
        </button>
      </div>
    </div>
  );
}
