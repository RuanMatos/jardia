# Plano de Aprimoramento de Autonomia — Jarda Cognitive Architecture

## Objetivo
Transformar o Jarda de um **assistente reativo** (responde a comandos) em um **agente cognitivo autônomo** que:
- Pensa por si só (loop de raciocínio contínuo em background)
- Pesquisa na web proativamente quando detecta lacunas
- Mantém memória persistente e a usa para síntese autônoma
- Executa tarefas complexas decompostas sem supervisão constante

---

## 1. Loop de Raciocínio Autônomo (Background Thinking)

### 1.1 Conceito
Um `asyncio.Task` persistente que roda independentemente de `handle_turn()`, executando ciclos de:
1. **Inspeção de lacunas** → `build_active_learning_queue()` (já existe)
2. **Seleção de objetivo** → escolhe item de maior prioridade
3. **Planejamento** → decompõe em sub-tarefas (pesquisa, síntese, ação)
4. **Execução** → usa ferramentas (web, programador, MCP) com governança
5. **Consolidação** → escreve resultados na memória (neurônios/episódios)
6. **Auto-avaliação** → feedback hebbiano interno (utility baseado em surprise reduction)

### 1.2 Arquitetura
```python
# Em JardaOrchestrator
async def _autonomous_reasoning_loop(self) -> None:
    """Loop contínuo de raciocínio autônomo (roda enquanto kill_switch inativo)."""
    while not self.governance.kill_switch_active:
        try:
            await self._autonomous_cycle()
        except Exception as e:
            self.audit_log.append("autonomous_cycle_error", {"error": str(e)})
        await asyncio.sleep(self.params.autonomous_cycle_interval)  # ex: 60s
```

### 1.3 Parâmetros Novos (CognitiveParams)
```python
autonomous_enabled: bool = True           # Master switch
autonomous_cycle_interval: float = 60.0   # Segundos entre ciclos
autonomous_max_actions_per_cycle: int = 3 # Limita ações por ciclo
autonomous_min_priority_threshold: float = 0.6  # Prioridade mínima para agir
autonomous_web_search_auto_approve: bool = True  # Auto-aprova busca em modo autônomo
```

---

## 2. Habilitação de Pesquisa Web Autônoma

### 2.1 Problema Atual
- Default `ON_DEMAND_APPROVAL` exige aprovação **por consulta**
- `WebResearchToolset.search()` retorna `{"queued": True, "approval": ...}` 
- Frontend `WebSearchPanel` mostra banner de aprovação mas não há fluxo automático

### 2.2 Solução: Modo `ASSISTED_CONTINUOUS` + Auto-Aprovação Contextual

**Opção A (Recomendada): Novo parâmetro de governança**
```python
# Em GovernanceManager
def check_web_access(self, url_or_query: str, context: str = "user") -> Tuple[bool, str, bool]:
    # context: "user" | "autonomous" | "researcher"
    if context == "autonomous" and self.network_mode == NetworkMode.ASSISTED_CONTINUOUS:
        return True, "Autônomo autorizado em modo contínuo.", False
    # ... lógica existente
```

**Opção B: Override no WebResearchToolset**
```python
async def search(self, query: str, max_results: int = 5, 
                 approved_override: bool = False,
                 autonomous_context: bool = False) -> Dict[str, Any]:
    if autonomous_context and self.governance.network_mode == NetworkMode.ASSISTED_CONTINUOUS:
        approved_override = True  # Bypass approval queue
    # ... resto igual
```

### 2.3 Mudança de Default
- `jarda_network_mode` default: `ON_DEMAND_APPROVAL` → `ASSISTED_CONTINUOUS` (com flag `autonomous_web_search_auto_approve`)
- Usuário pode voltar para `OFFLINE_STRICT` via UI de governança

---

## 3. Memória Persistente para Pensamento Autônomo

### 3.1 O que Já Existe ✓
- L2 SQLite: neurônios, sinapses, eventos episódicos, feedback
- L2 HNSW: busca vetorial O(log N)
- L3 Audit: log de todas as operações
- Consolidação batch (30 min): episódico → semântico

### 3.2 Lacunas para Autonomia
| Lacuna | Solução |
|--------|---------|
| **Recall semântico proativo** | `recall_for_reasoning(query: str, k: int)` - busca neurônios relevantes para um objetivo |
| **Replay episódico** | `replay_recent_episodes(limit: int)` - recupera episódios recentes para contexto |
| **Síntese autônoma** | `synthesize_from_memory(topic: str)` - gera hipóteses a partir de memórias relacionadas |
| **Memória de trabalho** | `WorkingMemory` efêmera por ciclo autônomo (contexto temporário) |

### 3.3 Novos Métodos no Orchestrator
```python
async def autonomous_recall(self, goal: str, k: int = 10) -> AttentionWindow:
    """Recupera memórias relevantes para um objetivo autônomo."""
    return await self._compute_context_window(goal, persist_activations=False)

async def autonomous_synthesize(self, topic: str) -> List[Neuron]:
    """Gera hipóteses bissociativas a partir de memórias sobre um tópico."""
    window = await self.autonomous_recall(topic)
    # Usa synthesize_bissociations + cria neurônios HIPOTESE
    ...

async def store_autonomous_finding(self, content: str, source: str, confidence: float) -> Neuron:
    """Persiste descoberta do ciclo autônomo como neurônio com proveniência 'autonomous'."""
    ...
```

---

## 4. Capacidades de Autonomia Completa

### 4.1 Planejamento e Decomposição (Novo Módulo: `cognitive/planner.py`)
```python
class AutonomousPlanner:
    """Decompõe objetivos em plano executável com ferramentas."""
    
    async def decompose_goal(self, goal: str, available_tools: List[str]) -> List[ActionStep]:
        # Usa LLM (Ollama/Gemini) para gerar plano estruturado
        # Retorna: [{"tool": "web_tools.search", "args": {...}, "expected_outcome": "..."}, ...]
    
    async def execute_plan(self, plan: List[ActionStep], orchestrator: JardaOrchestrator) -> ExecutionResult:
        # Executa passos sequencialmente, adapta se falhar
```

### 4.2 Auto-Monitoramento e Meta-Cognição
- **Confiança calibrada**: track success rate de ações autônomas
- **Circuit breaker**: pausa autonomia se taxa de erro > threshold
- **Relatório de atividade**: log periódico do que o agente fez sozinho

### 4.3 Integração com Ferramentas Existentes
| Ferramenta | Uso Autônomo |
|------------|--------------|
| `web_tools.search/fetch` | Pesquisa gaps detectados por active learning |
| `programmer.list_files/read/write` | Refatoração, criação de código, testes |
| `mcp_hub` | Ações em servidores MCP (git, filesystem, etc.) |
| `consolidate` | Força consolidação após aprendizado significativo |

---

## 5. Mudanças na API e Frontend

### 5.1 Novos Endpoints (`routes_autonomy.py`)
```
POST   /api/autonomy/start          # Inicia loop autônomo
POST   /api/autonomy/stop           # Para loop autônomo
GET    /api/autonomy/status         # Estado: running, last_cycle, actions_today
GET    /api/autonomy/activity       # Log de ações autônomas recentes
POST   /api/autonomy/goal           # Define objetivo de alto nível
POST   /api/autonomy/feedback       # Feedback humano em ação autônoma (utility)
```

### 5.2 Frontend - Novo Componente `AutonomyPanel.tsx`
- Toggle ON/OFF do loop autônomo
- Status em tempo real (ciclo atual, ações executadas)
- Lista de objetivos ativos
- Feed de atividade ("Agente pesquisou X", "Agente criou neurônio Y")
- Botão de feedback (👍/👎) em ações autônomas

---

## 6. Plano de Implementação (Ordenado por Dependência)

### Fase 1: Fundação (Semana 1)
- [ ] Adicionar parâmetros `autonomous_*` em `CognitiveParams` (`config.py`)
- [ ] Implementar `autonomous_recall()` e `autonomous_synthesize()` no `Orchestrator`
- [ ] Adicionar `autonomous_context` flag no `WebResearchToolset.search()`
- [ ] Modificar `GovernanceManager.check_web_access()` para aceitar contexto

### Fase 2: Loop Autônomo (Semana 2)
- [ ] Implementar `_autonomous_reasoning_loop()` no `Orchestrator`
- [ ] Integrar `LifelongLearner.build_active_learning_queue()` como fonte de objetivos
- [ ] Adicionar `_execute_autonomous_action()` que usa ferramentas com governance
- [ ] Implementar auto-feedback hebbiano baseado em `surprise_reduction`

### Fase 3: Planejamento (Semana 3)
- [ ] Criar `cognitive/planner.py` com `AutonomousPlanner`
- [ ] Integrar LLM (Ollama) para decomposição de objetivos
- [ ] Adicionar execução de plano com retry/fallback

### Fase 4: API e Frontend (Semana 4)
- [ ] Criar `routes_autonomy.py` com endpoints REST
- [ ] Criar `AutonomyPanel.tsx` + integrar no `App.tsx`
- [ ] WebSocket para updates em tempo real de atividade autônoma

### Fase 5: Testes e Ajuste (Semana 5)
- [ ] Testes de integração: ciclo autônomo completo
- [ ] Teste de stress: loop rodando 24h sem vazamento de memória
- [ ] Ajuste de parâmetros (`autonomous_cycle_interval`, `min_priority_threshold`)
- [ ] Documentação de uso no `jarda_ui.html` e README

---

## 7. Riscos e Mitigações

| Risco | Probabilidade | Impacto | Mitigação |
|-------|--------------|---------|-----------|
| Loop autônomo consome muitos recursos (CPU/API) | Alta | Médio | `autonomous_cycle_interval` configurável; kill switch global; rate limiting por ciclo |
| Ações autônomas destrutivas (arquivos, comandos) | Média | Alto | Governança: `ReversibilityLevel.IRREVERSIBLE_OR_EXTERNAL` sempre exige aprovação; sandbox filesystem |
| Web search descontrolado (custo, viés) | Média | Médio | `autonomous_max_actions_per_cycle`; `autonomous_web_search_auto_approve` toggle; domain ACL |
| Alucinação/síntese ruim polui memória | Média | Alto | Confiança máxima `rho_synth * min(parent_eps)` (H3); status `NEEDS_REVIEW` para hipóteses autônomas; feedback humano |
| Deadlock no loop (exceção não tratada) | Baixa | Alto | Try/catch amplo no loop; watchdog externo reinicia task se travar |

---

## 8. Validação (Definition of Done)

1. **Loop roda continuamente** por 1h sem erros, loga atividade no L3
2. **Agente detecta gap** → pesquisa web → cria neurônio HIPOTESE → consolida em batch
3. **Frontend mostra** status "Autônomo: ATIVO", feed de ações, toggle funcional
4. **Kill switch** para loop instantaneamente
5. **Modo OFFLINE_STRICT** bloqueia ações autônomas externas
6. **Feedback humano** (👍/👎) ajusta pesos hebbianos de neurônios autônomos
7. **Testes passam**: 105 existentes + 15 novos testes de autonomia

---

## 9. Fora do Escopo (Future Work)
- Multi-agente (vários Jarda colaborando)
- Persistência de objetivos entre reinicializações (serialização de plano)
- Interface de linguagem natural para definir objetivos ("pesquise sobre X e me dê um relatório")
- Integração com ferramentas externas via MCP (browser automation, code execution sandbox)

---

## Próximo Passo
Confirmar este plano com o usuário. Decisões pendentes:
1. **Default de `jarda_network_mode`**: manter `ON_DEMAND_APPROVAL` ou mudar para `ASSISTED_CONTINUOUS`?
2. **Auto-aprovação web**: apenas em contexto autônomo ou também para role `researcher`?
3. **Intervalo do ciclo**: 60s é razoável ou deve ser configurável por usuário?
4. **Prioridade mínima**: 0.6 (alto) ou 0.4 (mais proativo)?