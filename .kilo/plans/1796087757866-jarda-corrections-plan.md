# Plano de Correções e Melhorias — Jarda Cognitive Architecture

**Data:** 2026-12-01  
**Base:** Especificação Unificada (Visão + Data + Neurônio Digital) vs. Implementação Atual  
**Objetivo:** Corrigir gaps críticos e alinhar implementação à especificação.

---

## Resumo dos Gaps Críticos

| # | Área | Spec Esperado | Implementação Atual | Severidade |
|---|------|---------------|---------------------|------------|
| 1 | Busca Web | Pesquisador ativo com governança | Implementado mas **bloqueado por OFFLINE_STRICT**; só roda no role RESEARCHER | 🔴 Crítico |
| 2 | Neurônios em A_t (Frontend) | Exibir janela de atenção ativa em tempo real | **Endpoint `/api/graph` não retorna `attention_window`** | 🔴 Crítico |
| 3 | Pré-Requisição Tempo Real (t < t_req) | WebSocket avaliando rascunho enquanto digita | WebSocket existe mas **frontend não usa** | 🟠 Alto |
| 4 | Aprendizado Contínuo + Busca | Active Learning dispara busca sob autorização | `build_active_learning_queue()` existe mas **não conectado à busca web** | 🟠 Alto |
| 5 | Personalidade / Curiosidade | Apego Seguro + Anti-Sycophancy sem bloquear opiniões | **Bloqueia "com certeza absoluta" / "você tem toda razão"** indevidamente | 🟠 Alto |
| 6 | Consolidação Episódica → Semântica | Batch offline com filtro construtivo | Implementado mas **não agendado/triggerado** | 🟡 Médio |
| 7 | Contenção NELL (Lineage) | Propagação de invalidação por proveniência | Implementado em `DataAuditor` mas **não exposto no Dashboard** | 🟡 Médio |
| 8 | Tailwind CDN | Produção sem CDN | `jarda_ui.html` ainda usa CDN; frontend Vite OK | 🟢 Baixo |

---

## Plano de Ação Priorizado

### Fase 1 — Correções Críticas (Bloqueiam uso básico)

#### 1.1 Habilitar Busca Web no Modo Correto
**Arquivos:** `backend/jarda/config.py`, `backend/jarda/runtime/orchestrator.py`, `backend/jarda/runtime/tools_web.py`

- [ ] Alterar default `jarda_network_mode` para `"ON_DEMAND_APPROVAL"` (permite busca com aprovação)
- [ ] No `orchestrator.py`, permitir busca web também no role `ASSISTANT` quando lacuna detectada (não só RESEARCHER)
- [ ] Conectar `LifelongLearner.build_active_learning_queue()` → disparar `web_tools.search()` automaticamente quando `network_mode != OFFLINE_STRICT` e houver gap epistêmico
- [ ] Adicionar endpoint `/api/web/search` para busca manual via Dashboard

#### 1.2 Corrigir Endpoint `/api/graph` para Retornar `attention_window`
**Arquivos:** `backend/jarda/api/routes_graph.py`, `backend/jarda/runtime/orchestrator.py`

- [ ] Adicionar campo `attention_window` na resposta de `/api/graph`:
  ```python
  # Em routes_graph.py, get_graph():
  _, _, window, _ = await orch._compute_context_window("", persist_activations=False)
  return {
      "neurons": [...],
      "synapses": [...],
      "lineage": [...],
      "hot_activations": orch.l1_cache.hot_activations,
      "attention_window": window.model_dump(),  # NOVO
  }
  ```
- [ ] Frontend `jarda_ui.html` já espera `data.attention_window.items` — vai funcionar automaticamente

#### 1.3 Ativar Pré-Requisição Tempo Real no Frontend
**Arquivos:** `jarda_ui.html`

- [ ] Conectar WebSocket `/ws/pre-request` para avaliar rascunho enquanto usuário digita
- [ ] Mostrar indicador visual de `should_call` / `omega` em tempo real (badge no input)
- [ ] Exibir `pre_call` message inline quando `should_call=true` antes do envio

---

### Fase 2 — Correções de Comportamento (Personalidade & Curiosidade)

#### 2.1 Ajustar Anti-Sycophancy para Não Bloquear Opiniões Válidas
**Arquivo:** `backend/jarda/cognitive/personality.py`

- [ ] Remover bloqueio de `"com certeza absoluta"` e `"você tem toda razão"` no `audit_response_safety()` — esses são opiniões válidas, não bajulação
- [ ] Refinar `_detect_anti_sycophancy()`: só disparar quando há **pressão assertiva** + **fato/regra verificada em conflito** (já implementado, mas threshold pode estar sensível)
- [ ] Adicionar teste: usuário expressando opinião forte sem contradizer fato → não deve disparar anti-sycophancy

#### 2.2 Garantir Curiosidade (ICM) e Active Learning Funcionais
**Arquivos:** `backend/jarda/cognitive/lifelong.py`, `backend/jarda/runtime/orchestrator.py`

- [ ] No `handle_turn()`, após `_compute_context_window()`, chamar `lifelong.build_active_learning_queue()` e se houver itens de alta prioridade + `network_mode != OFFLINE_STRICT` → disparar busca web automática ou sugerir ao usuário
- [ ] Expor fila de active learning no `/api/governance/status` (já exposto como `active_learning_queue`)

---

### Fase 3 — Funcionalidades de Produção (Dashboard & Governança)

#### 3.1 Expor Contenção NELL (Lineage) no Dashboard
**Arquivos:** `backend/jarda/api/routes_graph.py` (novo endpoint), `backend/jarda/api/routes_governance.py`

- [ ] Endpoint `GET /api/neurons/{id}/lineage` já existe — verificar se retorna `ancestors` e `descendants` corretamente
- [ ] Adicionar endpoint `POST /api/governance/invalidate` que chama `DataAuditor.propagate_invalidation()` para invalidação em cascata via Dashboard

#### 3.2 Agendar Consolidação Batch (Episódico → Semântico)
**Arquivos:** `backend/jarda/runtime/orchestrator.py`, `backend/jarda/cognitive/lifelong.py`

- [ ] Adicionar task periódica (ex: a cada 30 min ou ao atingir N eventos episódicos) que chama `LifelongLearner.run_batch_consolidation()`
- [ ] Expor botão "Consolidar Agora" no Dashboard (`POST /api/governance/consolidate` já existe)

#### 3.3 Kill Switch & Telemetria de Deriva
**Arquivos:** `backend/jarda/runtime/governance.py`, `backend/jarda/api/routes_governance.py`

- [ ] Verificar se `kill_switch_active` bloqueia tudo corretamente (já implementado)
- [ ] Adicionar métrica `contradiction_rate` no `/api/governance/status` para auto-kill switch quando > threshold

---

### Fase 4 — Frontend de Produção (Vite/React)

#### 4.1 Migrar `jarda_ui.html` → Frontend Vite/React
**Arquivos:** `frontend/src/components/`, `frontend/src/App.tsx`

- [ ] Criar componente `CognitiveRadar.tsx` com `attention_window` em tempo real (usando `/api/graph` + WebSocket)
- [ ] Criar componente `PreCallBanner.tsx` para exibir chamadas prévias inline
- [ ] Criar componente `WebSearchPanel.tsx` para busca manual e aprovação de consultas pendentes
- [ ] Remover `<script src="https://cdn.tailwindcss.com">` do `jarda_ui.html` (já feito no frontend Vite)

#### 4.2 Tailwind sem CDN (Já OK no Frontend Vite)
- [ ] Confirmar `npm run build` gera CSS processado (já verificado: 26KB em `dist/assets/index-*.css`)

---

## Validação & Testes

| Teste | Comando | Critério de Sucesso |
|-------|---------|---------------------|
| Busca web funcional | `curl -X POST /api/chat -d '{"role_mode":"researcher","message":"busque sobre X"}'` | Retorna itens sanitizados |
| A_t carrega no frontend | Abrir `jarda_ui.html` → Sidebar "Neurônios em A_t" | Lista neurônios com scores |
| Pré-chamada tempo real | Digitar no chat → WebSocket `/ws/pre-request` | Badge mostra `should_call`/`omega` |
| Anti-sycophancy não bloqueia opinião | Enviar "Tenho certeza que X é melhor" | Resposta normal, sem guardrail |
| Active learning → busca | Criar hipótese de baixa confiança + network ON_DEMAND | Busca web disparada/sugerida |
| Consolidação batch | `POST /api/governance/consolidate` | Processa eventos episódicos → neurônios |
| Lineage invalidação | `POST /api/neurons/{id}/invalidate` | Cascata propaga, L1 invalidado |

---

## Perguntas de Design (Para Alinhamento)

1. **Default Network Mode:** Manter `OFFLINE_STRICT` como default (mais seguro) ou mudar para `ON_DEMAND_APPROVAL` (mais útil)?
   - *Recomendação:* `ON_DEMAND_APPROVAL` — permite fluxo completo com governança

2. **Busca Web no Role ASSISTANT:** Permitir busca automática quando lacuna detectada, ou só no RESEARCHER?
   - *Recomendação:* Permitir no ASSISTANT com `active_learning_queue` trigger, mas sempre sob aprovação (ON_DEMAND_APPROVAL)

3. **WebSocket Pré-Requisição:** Enviar avaliação a cada keystroke (latência) ou com debounce (ex: 300ms)?
   - *Recomendação:* Debounce 300ms + throttling no backend

4. **Frontend:** Usar apenas Vite/React (porta 5173 com proxy `/api` → 8000) ou manter `jarda_ui.html` como fallback?
   - *Recomendação:* Vite/React como principal; `jarda_ui.html` só para debug rápido

---

## Ordem de Execução Sugerida

```
1. config.py: network_mode = "ON_DEMAND_APPROVAL"
2. routes_graph.py: adicionar attention_window no /api/graph
3. jarda_ui.html: conectar WebSocket /ws/pre-request + corrigir fetchMetrics()
4. orchestrator.py: conectar active_learning_queue → web_tools.search()
5. personality.py: remover bloqueio de opiniões válidas no audit_response_safety()
6. lifelong.py/orchestrator.py: agendar batch_consolidation periódica
7. Frontend Vite: componentes CognitiveRadar, PreCallBanner, WebSearchPanel
8. Testes de integração end-to-end
```

---

## Arquivos Afetados (Resumo)

```
backend/jarda/config.py                    # network_mode default
backend/jarda/api/routes_graph.py          # + attention_window
backend/jarda/runtime/orchestrator.py      # active learning → web search; batch consolidation
backend/jarda/cognitive/personality.py     # anti-sycophancy refino
backend/jarda/cognitive/lifelong.py        # trigger consolidation
jarda_ui.html                              # WebSocket pre-request + fetchMetrics fix
frontend/src/App.tsx                       # novos componentes (Radar, PreCall, WebSearch)
frontend/src/components/*.tsx              # componentes UI
```

---

Pronto para implementação. Quer que eu inicie pela **Fase 1** (correções críticas) ou prefere ajustar alguma decisão de design primeiro?