---
name: jarda-spec-audit
description: >-
  Use after changing cognitive equations, parameters in CognitiveParams, or
  personality/allostasis rules to verify hypotheses H1-H5 and spec invariants.
---

# Jarda Spec Audit

Audita conformidade matemática com a Especificação Unificada (Visão + Data + Neurônio Digital).

## Passos
1. Rodar toda a suíte de testes unitários e hipóteses H1–H5:
   `.venv\Scripts\python.exe -m pytest -v`
2. Verificar individualmente a contenção de contágio NELL e o MLP XOR:
   `.venv\Scripts\python.exe -m pytest tests/test_epistemic_lineage.py tests/test_subsymbolic_icm.py tests/test_hypotheses_h1_h5.py -v`
3. Confirmar via `/api/lab/run-suite` que todos os indicadores visuais no Laboratório estão verdes.
