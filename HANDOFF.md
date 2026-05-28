# Handoff — 2026-05-28 (fecho do dia)

Branch: `test/n8n`. Solução intermédia para alinhar amanhã com a equipa.

## TL;DR

- Benchmark honesto montado: **6 modelos × 6 datasets × 5 estratégias de augmentação**, holdout fixo e auditável (`data/training/benchmark/`).
- **Achado principal**: augmentação estatística pura (jitter, mixup, syn LGBM-fit) **não baixa o MAE** num holdout honesto. Só augmentação com **priors físicos** funciona.
- **Melhor combinação**: XGBoost + `dataset_extrapolate50` → **MAE 9.59 s** (−19.9% vs baseline real CatBoost 11.97 s).
- Pipeline real ECOCIAF ligado (extração via Gemini 3.5), splitter generalizado para `PICUALT` e `ROBIDOS` além de `ECOCIAF`.

Detalhes completos: ver [`BENCHMARK_CONTEXT.md`](BENCHMARK_CONTEXT.md).

## O que mudou hoje (código)

| Área | Ficheiros | Nota |
|---|---|---|
| Extração | `src/pipeline/extraction/splitter.py` | regex aceita `PICUALT`/`ROBIDOS`; filtra falsos positivos (`IS*`, `MMBF`, `PROCESSO`) |
| Pipeline | `src/pipeline/picua_times.py` | parser dos Excels PICUA (Inês + Beatriz) + ECOCIAF, mapeados para 14 ops canónicas |
| Treino | `src/pipeline/train.py` | CatBoost/LightGBM/XGBoost + ensemble, validação LOPO, estratificação por `placagem_dupla` |
| CLI | `src/pipeline/cli.py` | novo comando `pipeline train --trials N` |
| Augmentação | `scripts/augment_strategies.py`, `augment_ecociaf.py`, `augment_human.py` | jitter, mixup, syn LGBM-fit, physics, extrapolate |
| Benchmark | `scripts/benchmark_setup.py`, `benchmark_train.py`, `benchmark_report.py` | holdout fixo + treino idempotente por (dataset, modelo) + relatório HTML |
| Extração PICUA | `scripts/extract_picua_text.py` | extração de texto dos PDFs PICUA para inspeção |

## Mensagem para o pitch (dois ângulos válidos)

1. **Augmentação estatística pura não chega** com 8 painéis → recolher mais reais é a via segura.
2. **Augmentação com priors físicos** (tabelas MTM, fórmulas de engenharia) consegue **−20%** com os mesmos dados. Combinar ambas será multiplicativo.

A história honesta (extrapolate −20%) é mais forte do que a inflada que o leakage anterior dava (14.83 → 5.46s).

## Próximos passos para amanhã (proposta)

- [ ] **Decidir** se vamos a fundo na augmentação física ou paramos para recolher mais painéis reais.
- [ ] Se augmentação física: codificar mais MTM rules em `scripts/augment_strategies.py::physics`.
- [ ] Validar a extrapolação fora-da-convex-hull com outro holdout (rotação dos painéis).
- [ ] Limpar `data/training/model_real_only/` se decidirmos manter só `model/` como canónico.
- [ ] Decidir destino do `BENCHMARK_CONTEXT.md` (mover para `docs/` ou manter na raiz).

## Como reproduzir o benchmark

```bash
python scripts/benchmark_setup.py                                    # cria holdout + datasets (idempotente)
python scripts/benchmark_train.py --dataset <name> --model <name>    # treina 1 célula
python scripts/benchmark_report.py                                   # gera report.html
```
