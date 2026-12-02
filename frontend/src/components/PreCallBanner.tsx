import { AlertTriangle, CheckCircle2, Sparkles, X, Zap } from 'lucide-react';
import type { ChatResponse, PreCallMessage } from '../types';

interface Props {
  response: ChatResponse;
  onResolve: (resolution: string) => void;
  onCancel: () => void;
  customCalibration: string;
  setCustomCalibration: (val: string) => void;
}

export function PreCallBanner({ response, onResolve, onCancel, customCalibration, setCustomCalibration }: Props) {
  if (!response.pre_call?.pre_call) return null;

  const preCall = response.pre_call.pre_call;

  return (
    <div className="bg-amber-950/30 border-2 border-amber-500/70 rounded-xl p-4 space-y-3 shadow-lg shadow-amber-950/30">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-amber-300 font-semibold text-sm">
          <AlertTriangle className="w-4 h-4" />
          <span>{preCall.title}</span>
        </div>
        <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-amber-900/60 text-amber-200">
          Ω={response.pre_call.omega.toFixed(2)} ≥ Θ={response.pre_call.threshold.toFixed(2)}
        </span>
      </div>
      <p className="text-sm text-slate-200">{preCall.message}</p>
      <div className="flex flex-wrap gap-2">
        {preCall.options.map((opt) => (
          <button
            key={opt}
            onClick={() => {
              if (opt.toLowerCase().includes('cancelar')) {
                onCancel();
              } else {
                onResolve(opt);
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
              onResolve(customCalibration);
            }
          }}
          className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium cursor-pointer"
        >
          Confirmar e prosseguir
        </button>
      </div>
    </div>
  );
}