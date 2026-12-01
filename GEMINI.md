# Regras do Projeto Jarda — Arquitetura Cognitiva Pessoal

## Invariantes Matemáticos

### Motor Cognitivo: Neurônio Digital $n_i$

- **Valência Inicial** $r_i(t_0) = \sigma(\alpha_1 S(x) + \alpha_2 U(x) + \alpha_3 I(x) - \alpha_4 R_{noise}(x))$
- **Propagação de Ativação** $a_i(t) = \frac{1}{1 + \exp(-\kappa(\tilde{a}_i(t) - \theta_{act}))}$
- **Plasticidade Hebbiana** $\Delta w_i = \eta_{plastic} a_i(t) u_t - \lambda_{forget} w_i$
- **Inibição Lateral Top-$K$** $P_i(t) = w_i a_i(t) (0.5 + 0.5\varepsilon_i) - \mu_{conflict} \sum_{e_{ki} < 0} a_k(t) |e_{ki}|$

### Chamada Prévia $C_{pre}$

- $\Omega(t) = \omega_{risk} Risk + \omega_{amb} Ambiguity + \omega_{opp} Opportunity + \omega_{conf} Conflict - \omega_{fatigue}^{eff} F(t)$
- $\theta_{call} = 0.68$, dispara $C_{pre}$ quando $\Omega(t) \ge \theta_{call}$

### Isolamento Epistêmico (H3)

- $\varepsilon_{new} \le 0.60 \cdot \min(\varepsilon_a, \varepsilon_b)$

---

## Política Default-Deny

### `OFFLINE_STRICT` (Padrão)
- Nenhuma busca web ou chamada à API externa
- Todas as respostas geradas localmente via Ollama

### `ON_DEMAND_APPROVAL`
- Chama externa requer aprovação explícita no Cockpit
- Contexto sanitizado antes de enviar

### `ASSISTED_CONTINUOUS`
- Chama externa automática para consultas complexas
- Contexto minimizado por Data

---

## Segurança: Tríade Sombria e Anti-Sycophancy

- **Anti-Sycophancy**: Respostas não concordam com premissas falsas sem verificação
- **Indirect Prompt Injection**: Todo texto externo encapsulado como `UNTRUSTED_DATA`
- **Kill Switch**: Interrompe todas as operações externas imediatamente

---

## Gestão de Memória

### L1 Cache (O(1))
- Hash SHA-256 normalizado
- Retorno exato quando $\varepsilon_i \ge \tau_{exact} = 0.85$

### L2 SQLite + HNSW
- WAL mode, mmap_size = 256MB
- Índice vetorial com HNSW em disco/RAM

### L3 JSONL Auditável
- Append-only, snapshot exportável
- Linha de provenance completa

---

## Exigências de Testes

**APÓS** qualquer alteração no núcleo cognitivo:

1. Execute `pytest tests/` - todos devem passar
2. Verifique que H1-H5 continuam satisfeitos
3. Atualize documentação se houver mudança de API

---

## Convenções de Código

- Python 3.11+ com type hints obrigatórios
- Funções públicas com `def func_name(...) -> ReturnType:`
- Logs estruturados via L3 auditável
- Não commitar segredos ou chaves APIs