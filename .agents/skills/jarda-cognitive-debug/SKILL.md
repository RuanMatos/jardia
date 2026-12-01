---
name: jarda-cognitive-debug
description: >-
  Use when diagnosing neuron activations, contradiction edges (e_ji < 0),
  attention window A_t selection, L1/L2 cache behavior, or pre-request Omega(t)
  interception logs in Jarda.
---

# Jarda Cognitive Debug

Procedimento para inspecionar o estado interno do grafo Visão + Data + Neurônio Digital.

## Passos
1. Verificar saúde do servidor e modo de rede:
   `curl -s http://127.0.0.1:8000/api/governance/status`
2. Consultar os neurônios ativos e arestas contraditórias:
   `curl -s http://127.0.0.1:8000/api/graph`
3. Inspecionar a trilha de auditoria L3 em `data/audit_log.jsonl`.
4. Verificar métricas da memória L1/L2 executando:
   `.venv\Scripts\python.exe -m pytest tests/test_memory_l1_l2_l3.py -v`
