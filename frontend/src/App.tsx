import React, { useState, useEffect } from 'react'

function App() {
  const [status, setStatus] = useState<{ status: string; app: string } | null>(null)
  const [graph, setGraph] = useState<{ neurons: any[]; synapses: any[]; lineage: any[] } | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/healthz')
      .then((r) => r.json())
      .then(setStatus)
      .catch((e) => setError(e.message))

    fetch('/api/graph')
      .then((r) => r.json())
      .then((data) => setGraph({ neurons: data.neurons ?? [], synapses: data.synapses ?? [], lineage: data.lineage ?? [] }))
      .catch((e) => setError(e.message))
  }, [])

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 antialiased">
      <header className="bg-slate-900 border-b border-slate-800 px-6 py-4 flex justify-between items-center shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center text-white font-bold">J</div>
          <div>
            <h1 className="text-lg font-bold tracking-tight">Jarda</h1>
            <p className="text-xs text-slate-400">Arquitetura Cognitiva Pessoal • Visão + Data + Neurônio Digital</p>
          </div>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-500 font-mono">
          <span className="flex items-center gap-1">
            <span className={`w-2 h-2 rounded-full ${status ? 'bg-emerald-500' : 'bg-slate-500'}`}></span>
            {status ? 'ONLINE' : 'OFFLINE'}
          </span>
          <span>•</span>
          <span>{status?.app ?? 'jarda'}</span>
        </div>
      </header>

      <div className="flex-1 flex overflow-hidden">
        <aside className="w-80 bg-slate-900 border-r border-slate-800 flex flex-col shrink-0">
          <div className="p-4 border-b border-slate-800">
            <h2 className="font-semibold text-slate-300">Cognitive Radar</h2>
            <p className="text-xs text-slate-500 mt-1">Loop pré-requisicao (t menor que t_req)</p>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            <div className="bg-slate-800 p-3 rounded-lg border border-slate-700 shadow-sm">
              <div className="flex justify-between items-start mb-2">
                <span className="text-xs font-medium text-slate-400">Ω(t)</span>
                <span className="text-sm font-mono font-bold text-indigo-400">{status?.status ?? '—'}</span>
              </div>
              <div className="w-full bg-slate-700 rounded-full h-2">
                {graph && (
                  <div
                    className="bg-indigo-600 h-2 rounded-full"
                    style={{ width: Math.min((graph.neurons.length / 10) * 100, 100) }}
                  ></div>
                )}
              </div>
            </div>

            <div className="bg-slate-800 p-3 rounded-lg border border-slate-700 shadow-sm">
              <h3 className="text-xs font-semibold text-slate-400 mb-2">Neurônios em A_t</h3>
              <div id="neuron-list" className="text-xs text-slate-400">
                {graph ? `Total: ${graph.neurons.length} neurônios, ${graph.synapses.length} sinapses, ${graph.lineage.length} lineage` : 'Carregando...'}
              </div>
            </div>

            <div className="mt-4 p-3 bg-indigo-500/10 rounded border border-indigo-500/20">
              <h3 className="text-xs font-bold text-indigo-400 mb-2">Ações Rápidas</h3>
              <button className="w-full py-2 text-left text-sm bg-white border border-slate-700 rounded hover:bg-slate-800 transition text-slate-900">
                Testar Chat
              </button>
            </div>

            {error && (
              <div className="bg-red-500/10 p-2 rounded border border-red-500/20 text-xs text-red-400">
                Erro: {error}
              </div>
            )}
          </div>
        </aside>

        <main className="flex-1 flex flex-col bg-slate-950 relative">
          <div className="flex-1 overflow-y-auto p-6 space-y-4" id="chat-messages">
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-full bg-indigo-100 flex items-center justify-center text-indigo-600 text-sm font-bold">J</div>
              <div className="bg-slate-800 p-3 rounded-xl rounded-tl-none max-w-[80%] border border-slate-700">
                <p className="text-sm text-slate-300">Olá! Sou o Jarda, sua arquitetura cognitiva pessoal. Interface Tailwind CSS (PostCSS/Vite) ativa.</p>
                <p className="text-[10px] text-slate-500 mt-1 font-mono">Build: Vite + Tailwind v4 (sem CDN)</p>
              </div>
            </div>
          </div>
        </main>
      </div>
    </div>
  )
}

export default App
