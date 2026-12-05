import { useState } from 'react';
import { Globe, Search, AlertCircle, Loader2, ExternalLink, ShieldCheck, Check, X } from 'lucide-react';
import { jardaApi } from '../api';
import type { GovernanceStatus, NetworkMode } from '../types';

interface SearchResultItem {
  title: string;
  url: string;
  untrusted_excerpt: string;
}

interface Props {
  status: GovernanceStatus | null;
  onSearchComplete: (results: SearchResultItem[]) => void;
  onStatusRefresh?: () => void;
}

const NETWORK_MODES: Array<{ value: NetworkMode; label: string; desc: string }> = [
  { value: 'OFFLINE_STRICT', label: 'Offline Estrito', desc: 'Bloqueia toda consulta externa' },
  { value: 'ON_DEMAND_APPROVAL', label: 'Sob Demanda', desc: 'Pede sua aprovação por consulta' },
  { value: 'ASSISTED_CONTINUOUS', label: 'Assistido Contínuo', desc: 'Libera buscas automaticamente' },
];

export function WebSearchPanel({ status, onSearchComplete, onStatusRefresh }: Props) {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<SearchResultItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [switchingMode, setSwitchingMode] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [approval, setApproval] = useState<{ id: string; payload: Record<string, unknown>; description?: string } | null>(null);

  const networkMode = (status?.network_mode ?? 'OFFLINE_STRICT') as NetworkMode;
  const canSearch = networkMode !== 'OFFLINE_STRICT' && !status?.kill_switch_active;

  async function handleModeChange(mode: NetworkMode) {
    setSwitchingMode(true);
    setError(null);
    try {
      await jardaApi.setNetworkMode(mode);
      onStatusRefresh?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro ao alterar modo de rede');
    } finally {
      setSwitchingMode(false);
    }
  }

  async function handleDirectSearch() {
    if (!query.trim() || loading) return;
    setLoading(true);
    setError(null);
    setApproval(null);

    try {
      const res = await jardaApi.webSearch(query.trim(), 5, false);
      if (res.ok && res.items) {
        setResults(res.items);
        onSearchComplete(res.items);
      } else if (res.queued && res.approval) {
        setApproval(res.approval);
        onStatusRefresh?.();
      } else if (res.blocked || res.error) {
        setError(res.reason || res.error || 'Consulta bloqueada pela governança.');
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro na busca web');
    } finally {
      setLoading(false);
    }
  }

  async function decidePending(approvalId: string, approve: boolean) {
    setLoading(true);
    setError(null);
    try {
      const res = await jardaApi.decideApproval(approvalId, approve);
      setApproval(null);
      if (approve && res.execution?.items) {
        setResults(res.execution.items);
        onSearchComplete(res.execution.items);
      } else if (approve && res.execution?.error) {
        setError(res.execution.error);
      } else if (approve && res.execution?.reason) {
        setError(res.execution.reason);
      }
      onStatusRefresh?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro ao decidir aprovação');
    } finally {
      setLoading(false);
    }
  }

  const pendingApprovals = status?.pending_approvals ?? [];

  return (
    <div className="bg-[#1e1f20] border border-white/10 rounded-2xl p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 font-medium text-sm text-slate-100">
          <Globe className="w-4 h-4 text-sky-400" />
          <span>Pesquisa Web & Permissões de Internet</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {NETWORK_MODES.map((m) => (
            <button
              key={m.value}
              onClick={() => handleModeChange(m.value)}
              disabled={switchingMode}
              title={m.desc}
              className={`px-3 py-1.5 rounded-full text-xs font-medium transition cursor-pointer ${
                networkMode === m.value
                  ? 'bg-sky-500/20 text-sky-300 border border-sky-400/50'
                  : 'bg-[#131314] text-slate-400 border border-white/10 hover:text-slate-200'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-2 rounded-xl bg-[#131314] border border-white/10 flex items-center gap-2">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && handleDirectSearch()}
          placeholder={
            canSearch
              ? 'Digite uma consulta para buscar na internet...'
              : 'Selecione "Sob Demanda" ou "Assistido Contínuo" acima para habilitar'
          }
          className="flex-1 bg-transparent px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
          disabled={!canSearch || loading}
        />
        <button
          onClick={handleDirectSearch}
          disabled={!canSearch || loading || !query.trim()}
          className="px-4 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-white text-sm font-medium cursor-pointer transition"
        >
          {loading ? (
            <span className="flex items-center gap-1.5"><Loader2 className="w-4 h-4 animate-spin" /> Buscando...</span>
          ) : (
            <span className="flex items-center gap-1.5"><Search className="w-4 h-4" /> Buscar</span>
          )}
        </button>
      </div>

      {!canSearch && (
        <div className="p-3 rounded-xl bg-amber-950/30 border border-amber-500/30 text-amber-200 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-amber-400" />
          <span>
            {status?.kill_switch_active
              ? 'Kill Switch global ativo: todo tráfego externo está bloqueado.'
              : 'Modo Offline Estrito ativo (Default-Deny). Escolha "Sob Demanda" ou "Assistido Contínuo" acima para consultar a internet.'}
          </span>
        </div>
      )}

      {error && (
        <div className="p-3 rounded-xl bg-rose-950/30 border border-rose-500/30 text-rose-200 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {approval && (
        <div className="p-3.5 rounded-xl bg-amber-950/30 border border-amber-500/40 text-amber-200 text-xs space-y-2.5">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-amber-400 shrink-0" />
            <span>
              Permissão necessária para busca: <strong>{String(approval.payload.query ?? approval.description ?? '')}</strong>
            </span>
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => decidePending(approval.id, true)}
              disabled={loading}
              className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium cursor-pointer"
            >
              <Check className="w-3.5 h-3.5" /> Aprovar e Buscar
            </button>
            <button
              onClick={() => decidePending(approval.id, false)}
              disabled={loading}
              className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-medium cursor-pointer"
            >
              <X className="w-3.5 h-3.5" /> Rejeitar
            </button>
          </div>
        </div>
      )}

      {pendingApprovals.length > 0 && !approval && (
        <div className="space-y-2">
          <div className="text-xs font-medium text-amber-300">Solicitações Pendentes ({pendingApprovals.length})</div>
          {pendingApprovals.map((pa) => (
            <div key={pa.id} className="p-3 rounded-xl bg-[#131314] border border-amber-500/30 flex items-center justify-between gap-3 text-xs">
              <div className="text-slate-200 truncate">{pa.description}</div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  onClick={() => decidePending(pa.id, true)}
                  className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white cursor-pointer"
                >
                  Aprovar
                </button>
                <button
                  onClick={() => decidePending(pa.id, false)}
                  className="px-2.5 py-1 rounded-lg bg-rose-600 hover:bg-rose-500 text-white cursor-pointer"
                >
                  Rejeitar
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {results.length > 0 && (
        <div className="space-y-2.5 max-h-96 overflow-y-auto pr-1">
          {results.map((item, idx) => (
            <div key={idx} className="p-3.5 rounded-xl bg-[#131314] border border-white/10 text-xs space-y-1.5">
              <div className="flex items-start justify-between gap-2">
                <a
                  href={item.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-1.5 text-sky-400 hover:text-sky-300 hover:underline font-medium"
                >
                  <span>{item.title || item.url}</span>
                  <ExternalLink className="w-3 h-3 shrink-0" />
                </a>
              </div>
              <div className="text-[11px] text-slate-500 truncate">{item.url}</div>
              <p className="text-slate-300 leading-relaxed">{item.untrusted_excerpt}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
