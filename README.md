# Jarda — Arquitetura Cognitiva Pessoal

IA pessoal autônoma multi-papel baseada na **Especificação Unificada: Arquitetura Cognitiva Visão + Data + Neurônio Digital**.

## Visão Geral

O Jarda combina um motor cognitivo simbólico/associativo com grafo de neurônios digitais, arbitragem pré-requisição, camada sub-simbólica com embeddings locais e aprendizado contínuo, execução híbrida local-first (Ollama) + API externa (Gemini), persistência em 3 níveis, personalidade computacional com salvaguardas psicológicas e um frontend visual completo.

## Funcionalidades

| Módulo | Descrição |
|--------|-----------|
| **Núcleo Cognitivo** | Grafo de neurônios digitais com tipos epistêmicos, confiabilidade, valência, propagação de ativação, plasticidade Hebbiana, esquecimento tipo Oja, competição Top-K e bissociação |
| **Pré-Requisição (C_pre)** | Loop contínuo de escuta em duas janelas com Índice de Intervenção Ω(t) e controle de fadiga F(t), emitindo 4 formatos de chamada prévia |
| **Camada Sub-Simbólica** | Embeddings locais CPU (ONNX/fastembed), índice HNSW, Módulo de Curiosidade Intrínseca (ICM), MLP preditivo de risco/ambiguidade/ruído, diagnóstico XOR de referência |
| **Execução Híbrida** | Processamento local via Ollama; tarefas complexas escalonadas para Gemini API com sanitização de contexto por Data |
| **Persistência** | L1 cache SHA-256 RAM O(1), L2 SQLite WAL + HNSW, L3 JSONL auditável |
| **Personalidade** | Big Five, vetor alostático dinâmico, Reavaliação Cognitiva, Anti-Sycophancy, Filtro de Valência Construtiva, Verificador Comportamental |
| **Governança** | Rede Default-Deny, Kill Switch, Anti-Loop, Isolamento contra Indirect Prompt Injection, Gate de Reversibilidade |
| **Agentes** | Programador, Pesquisador Web, MCP Client Hub, Orquestrador multi-papel |
| **Frontend** | Jarda Cognitive Cockpit (React + Vite + Tailwind): Chat + Radar Pré-Requisição, Grafo Sináptico, Personalidade & Alostase, Governança, Autonomia, Laboratório H1–H5 |

## Estrutura do Projeto

```
Jarda/
├── pyproject.toml              # Configuração Python e dependências
├── .env.example                # Variáveis de ambiente (sem segredos)
├── GEMINI.md                   # Regras e invariantes do projeto
├── jarda_mcp_config.json       # Configuração MCP para Antigravity
├── jarda_ui.html               # Interface web simples (estática)
├── backend/
│   └── jarda/
│       ├── main.py             # Entrypoint FastAPI
│       ├── config.py           # Settings + CognitiveParams
│       ├── cognitive/          # Motor cognitivo
│       │   ├── math_engine.py  # Equações do Neurônio Digital
│       │   ├── arbitration.py  # Visão + Data + C_pre
│       │   ├── personality.py  # Big Five + Alostase
│       │   ├── router.py       # Roteador híbrido C(t)
│       │   ├── subsymbolic.py  # Embeddings + ICM + XOR
│       │   ├── lifelong.py     # Aprendizado contínuo
│       │   └── models.py       # Pydantic models
│       ├── memory/             # Persistência L1/L2/L3
│       │   ├── l1_cache.py
│       │   ├── l2_sqlite.py
│       │   ├── l2_hnsw.py
│       │   └── l3_audit.py
│       ├── providers/          # Ollama, Gemini, Transformers Steering
│       ├── runtime/            # Governança, ferramentas, orquestrador, MCP
│       ├── api/                # Rotas FastAPI (chat, graph, governance, autonomy, lab)
│       └── mcp_server/         # Servidor MCP jarda-brain + app_ui.html
├── frontend/                   # React + Vite + Tailwind (Cockpit)
└── tests/                      # Testes pytest (10 arquivos)
```

## Requisitos

- Python 3.11+
- Node.js + npm (para o frontend)
- Ollama rodando localmente (porta 11434)
- Hardware recomendado: RTX 3050 6GB + 16.9 GB RAM (ou similar)

## Instalação

### 1. Clone o repositório

```bash
git clone https://github.com/RuanMatos/jardia.git
cd jardia
```

### 2. Backend (Python)

```bash
# Crie e ative o ambiente virtual
python -m venv .venv
.venv\Scripts\activate  # Windows
# ou
source .venv/bin/activate  # Linux/Mac

# Instale dependências
pip install -e .

# Copie o arquivo de exemplo de ambiente
copy .env.example .env  # Windows
# ou
cp .env.example .env  # Linux/Mac
```

### 3. Ollama

Certifique-se de que o Ollama está rodando:

```bash
ollama serve
```

E baixe um modelo (exemplo):

```bash
ollama pull qwen2.5-coder:7b
```

### 4. Frontend (opcional)

```bash
cd frontend
npm install
npm run dev
```

## Execução

### Inicialização Local Completa (Windows — Ollama `qwen2.5-coder:7b` + Backend + Frontend)

```powershell
.\start_local.ps1
```

### Backend FastAPI

```bash
.venv\Scripts\python.exe -m uvicorn jarda.main:app --host 127.0.0.1 --port 8000
```

Acesse:
- API: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/healthz
- Interface simples: abra `jarda_ui.html` no navegador

### Testes

```bash
.venv\Scripts\python.exe -m pytest tests/
```

## Variáveis de Ambiente (.env)

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | URL do Ollama local |
| `OLLAMA_MODEL` | `qwen2.5-coder:7b` | Modelo Ollama |
| `GEMINI_API_KEY` | `` | Chave da API Gemini (vazio = OFFLINE) |
| `GEMINI_MODEL` | `gemini-2.5-pro` | Modelo Gemini |
| `JARDA_NETWORK_MODE` | `OFFLINE_STRICT` | `OFFLINE_STRICT` \| `ON_DEMAND_APPROVAL` \| `ASSISTED_CONTINUOUS` |
| `JARDA_WORKSPACE_ALLOWLIST` | `c:/Users/ruyma/Documents/Jarda` | Workspace permitido |
| `JARDA_DATA_DIR` | `./data` | Diretório de dados |

## Modos de Rede (Default-Deny)

- **OFFLINE_STRICT**: Nenhuma busca web ou chamada externa. 100% local.
- **ON_DEMAND_APPROVAL**: Chamadas externas requerem aprovação explícita.
- **ASSISTED_CONTINUOUS**: Chamadas externas automáticas para consultas complexas.

## Testes Automatizados

Os testes cobrem:

1. `test_neuron_math.py` — Valência, propagação, Hebbiana, Top-K, bissociação
2. `test_pre_request_loop.py` — Ω(t), Fadiga F(t), tipos de C_pre
3. `test_subsymbolic_icm.py` — Embeddings, HNSW, ICM, XOR MLP
4. `test_epistemic_lineage.py` — Contenção NELL, anti-injection
5. `test_personality_allostasis.py` — Big Five, alostase, reavaliação
6. `test_memory_l1_l2_l3.py` — Cache L1, SQLite, HNSW, JSONL
7. `test_hybrid_router_tools.py` — Roteamento C(t), Kill Switch, reversibilidade
8. `test_hypotheses_h1_h5.py` — Experimentos quantitativos H1–H5
9. `test_integration.py` — Integração FastAPI + WebSocket
10. `test_autonomy.py` — Loop autônomo, rotas `/api/autonomy/*` e governança

## Arquitetura de Decisão

```
Usuário → Loop Pré-Requisição (Ω(t), F(t)) → Chamada Prévia C_pre
                                        ↓
                              Orquestrador Multi-Papel
                                        ↓
                    Núcleo Cognitivo (Visão + Data + Neurônio)
                                        ↓
                    Roteador C(t) → Ollama Local ou Gemini API
                                        ↓
                    Governança → Ferramentas (Programador, Web, MCP)
```

## Segurança

- Nenhuma chave secreta hardcoded (use `.env`)
- Modo `OFFLINE_STRICT` por padrão
- Sanitização de contexto antes de enviar para APIs externas
- Isolamento contra Indirect Prompt Injection (envelope `UNTRUSTED_DATA`)
- Kill Switch global para interromper operações externas
- Gate de reversibilidade para ações de código/shell

## Licença

Projeto privado — Arquitetura Cognitiva Pessoal Jarda.

## Desenvolvido com

- Python 3.11, FastAPI, Uvicorn
- Ollama (inferência local), Google Gemini API (escalonamento)
- fastembed + ONNX Runtime (embeddings CPU), hnswlib/usearch (índice vetorial)
- React + Vite + Tailwind CSS (frontend)
- pytest (testes automatizados)