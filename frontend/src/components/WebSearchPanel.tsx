import { useEffect, useState } from 'react';
import { Globe, Search, CheckCircle2, AlertCircle, Loader2, ExternalLink } from 'lucide-react';
import { jardaApi } from '../api';
import type { GovernanceStatus } from '../types';

interface Props {
  status: GovernanceStatus | null;
  onSearchComplete: (results: Array<{ title: string; url: string; untrusted_excerpt: string }>) => void;
}

export function WebSearchPanel({ status, onSearchComplete }: Props) {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<Array<{ title: string; url: string; untrusted_excerpt: string }>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [approval, setApproval] = useState<{ id: string; payload: Record<string, unknown> } | null>(null);

  useEffect(() => {
    // Check network mode from status
  }, [status]);

  const networkMode = status?.network_mode ?? 'OFFLINE_STRICT';
  const canSearch = networkMode !== 'OFFLINE_STRICT';

  async function handleSearch() {
    if (!query.trim() || loading) return;
    setLoading(true);
    setError(null);

    try {
      const res = await jardaApi.sendChat({
        message: query,
        role_mode: 'researcher',
        bypass_pre_call: true,
      });
      // The researcher role triggers web search via orchestrator
      // For now, we'll also call the direct search if available
      setLoading(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro na busca');
      setLoading(false);
    }
  }

  async function handleDirectSearch() {
    if (!query.trim() || loading) return;
    setLoading(true);
    setError(null);

    try {
      // Use the governance status to check if we can search
      if (!canSearch) {
        setError('Modo de rede OFFLINE_STRICT bloqueia busca web. Altere o modo de rede.');
        setLoading(false);
        return;
      }

      // Direct search via the web tools (this would need a dedicated endpoint)
      // For now, simulate via chat with researcher role
      const res = await jardaApi.sendChat({
        message: `Busque na web: ${query}`,
        role_mode: 'researcher',
        bypass_pre_call: true,
      });
      
      // Extract search results from tool events
      const searchEvents = res.tool_events?.filter((t: any) => t.tool === 'web_tools.search');
      const firstResult = searchEvents?.[0]?.result as { items?: Array<{ title: string; url: string; untrusted_excerpt: string }>; queued?: boolean; approval?: { id: string; payload: Record<string, unknown> } } | undefined;
      if (firstResult?.items) {
        setResults(firstResult.items);
        onSearchComplete(firstResult.items);
      }

      // Check for approval needed
      if (firstResult?.queued && firstResult?.approval) {
        setApproval(firstResult.approval);
      }
      setLoading(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Erro na busca');
      setLoading(false);
    }
  }

  async function approveSearch(approve: boolean) {
    if (!approval) return;
    try {
      await jardaApi.decideApproval(approval.id, approve);
      setApproval(null);
      if (approve) {
        // Re-run search after approval
        handleDirectSearch();
      }
    } catch (e) {
      console.error(e);
    }
  }

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-4">
      <div className="flex items-center gap-2 font-semibold text-sm">
        <Globe className="w-4 h-4 text-sky-400" />
        <span>Pesquisa Web (Governança: {status?.network_mode ?? 'OFFLINE_STRICT'})</span>
      </div>

      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex items-center gap-2">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyPress={(e) => e.key === 'Enter' && handleDirectSearch()}
          placeholder="Digite consulta para buscar na web..."
          className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100"
          disabled={!canSearch || loading}
        />
        <button
          onClick={handleDirectSearch}
          disabled={!canSearch || loading || !query.trim()}
          className="px-4 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-white text-sm font-medium cursor-pointer"
        >
          {loading ? (
            <span className="flex items-center gap-1"><Loader2 className="w-4 h-4 animate-spin" /> Buscando...</span>
          ) : (
            <span className="flex items-center gap-1"><Search className="w-4 h-4" /> Buscar</span>
          )}
        </button>
      </div>

      {!canSearch && (
        <div className="p-3 rounded bg-amber-950/30 border border-amber-700/50 text-amber-300 text-xs">
          <AlertCircle className="w-3 h-3 inline" /> Modo {networkMode} bloqueia busca web. Vá em Governança para alterar.
        </div>
      )}

      {error && (
        <div className="p-3 rounded bg-rose-950/30 border border-rose-700/50 text-rose-300 text-xs">
          <AlertCircle className="w-3 h-3 inline" /> {error}
        </div>
      )}

      {approval && (
        <div className="p-3 rounded bg-amber-950/30 border border-amber-700/50 text-amber-300 text-xs space-y-2">
          <div className="flex items-center gap-2">
            <AlertCircle className="w-4 h-4" />
            <span>Aprovação necessária para busca: <strong>{String(approval.payload.query)}</strong></span>
          </div>
          <div className="flex gap-2">
            <button onClick={() => approveSearch(true)} className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs">Aprovar</button>
            <button onClick={() => approveSearch(false)} className="px-3 py-1.5 rounded bg-rose-600 hover:bg-rose-500 text-white text-xs">Rejeitar</button>
          </div>
        </div>
      )}

      {results.length > 0 && (
        <div className="space-y-3 max-h-80 overflow-y-auto">
          {results.map((item, idx) => (
            <div key={idx} className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-xs space-y-1">
              <div className="flex items-start justify-between gap-2">
                <a href={item.url} target="_blank" rel="noopener noreferrer" className="flex items-center gap-1 text-sky-300 hover:text-sky-200 font-medium truncate">
                  {item.title}
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>
              <div className="text-slate-400 text-[11px]">{item.untrusted_excerpt.slice(0, 200)}...</div>
              <div className="flex items-center gap-1 text-[10px] text-slate-500">
                <span>Não confiável (sanitizado por Governança)</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}