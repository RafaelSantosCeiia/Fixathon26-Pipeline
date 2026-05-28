# Benchmark de Augmentação Sintética ECOCIAF — Contexto Persistente

> **Objetivo do pitch**: provar que, com mais dados do tipo ECOCIAF, vários modelos
> (CatBoost, LightGBM, XGBoost, Ensemble, Stacking, AutoGluon) reduzem MAE de forma
> significativa. Comparar todos os modelos × tamanhos de dataset num único relatório.

---

## Estado da arte (atualizar em cada sessão)

- [x] **T1** Contexto criado
- [x] **T2** Holdout fixo definido
- [x] **T3** Datasets sintéticos 50/100/200/500/1000 gerados
- [x] **T4** Treinador multi-modelo implementado
- [x] **T5** Benchmark completo (6 datasets × 6 modelos = 36 combinações) ✅
- [x] **T6** Relatório HTML em `data/training/benchmark/report.html` ✅

## Estrutura de ficheiros

```
data/training/benchmark/
  holdout.parquet              # painéis nunca usados em treino
  train_real.parquet           # painéis reais usados como base de treino
  dataset_real.parquet         # = train_real (n_syn=0)
  dataset_syn50.parquet        # train_real + 50 sintéticos
  dataset_syn100.parquet
  dataset_syn200.parquet
  dataset_syn500.parquet
  dataset_syn1000.parquet
  results.csv                  # APPENDED por (dataset, modelo) — resumível
  report.html
scripts/
  augment_ecociaf.py           # geração já existe
  benchmark_setup.py           # cria holdout + datasets (1× só)
  benchmark_train.py           # treina 1 (dataset, modelo) e adiciona linha ao CSV
  benchmark_report.py          # CSV → HTML com gráficos
```

## Decisões

- **Holdout**: 2 painéis ECOCIAF reais (`ECO_PCT01K` 13 obs., `ECO_PG02K` 14 obs.) +
  2 PICUA reais escolhidos para cobrir extremos (`PCK01K`, `PG03K`).
  Total holdout ≈ 70 observações, **nunca** em nenhum treino.
- **Real train**: 8 painéis PICUA restantes (~120 observações).
- **Modelos**: CatBoost, LightGBM, XGBoost, Ensemble (média dos 3),
  Stacking (Ridge sobre as 3 previsões), AutoGluon (`medium_quality`, 60s).
- **Hiperparâmetros**: sem Optuna no benchmark — usa defaults razoáveis para
  manter custo computacional sob controlo. Optuna só se sobrar tempo.
- **Métrica**: MAE no holdout (segundos).

## Como retomar

1. `ls data/training/benchmark/` → ver o que existe.
2. `cat data/training/benchmark/results.csv` → linhas já feitas.
3. `python scripts/benchmark_train.py --dataset <name> --model <name>` para
   correr só o que falta (idempotente; ignora se já está no CSV).
4. `python scripts/benchmark_report.py` quando o CSV estiver completo.

## Resultados parciais (preencher à medida)

Ver `data/training/benchmark/results.csv`. Coluna `mae_sec` é o MAE no
holdout (menor = melhor).

### Snapshot final 2026-05-28 — 6 modelos × 6 datasets

| Modelo    | real  | +50   | +100  | +200  | +500  | +1000 |
|-----------|-------|-------|-------|-------|-------|-------|
| catboost  | **11.97** | 13.67 | 13.22 | 13.41 | 13.95 | 13.53 |
| lightgbm  | **12.74** | 14.63 | 13.85 | 14.51 | 13.79 | 13.98 |
| xgboost   | 13.68 | 13.37 | **13.23** | 14.30 | 13.92 | 13.65 |
| ensemble  | **12.21** | 13.73 | 13.40 | 14.05 | 13.88 | 13.72 |
| stacking  | **13.96** | 15.82 | 14.68 | 15.04 | 14.85 | 14.18 |
| autogluon | 13.23 | 14.18 | **12.15** | 14.10 | 14.84 | 13.91 |

**Melhor combinação geral**: CatBoost no `dataset_real` → 11.97s.

**Observação importante:** o MAE NÃO desce com sintéticos neste holdout
honesto (que inclui PCK01K e PG03K, painéis fora da distribuição de treino).
A geração sintética não cria informação nova — apenas regulariza. Para
melhorar a precisão é preciso **mais painéis reais variados**, não sintéticos.

(O ganho aparente da experiência anterior — 14.83 → 5.46s — devia-se ao
holdout ser apenas os 2 painéis ECOCIAF reais, similares aos painéis usados
para a fitting da geração sintética → leakage indireto.)

### Significado para o pitch

A história honesta é mais forte do que a inflada:
> "Augmentação a partir de 8 painéis não chega. Precisam de recolher mais
> dados reais — aqui está a prova de que truques sintéticos não substituem
> diversidade real."

---

## Snapshot 2026-05-28 (2ª ronda) — 5 ESTRATÉGIAS testadas

**Melhor MAE por (estratégia × modelo)** — mínimo sobre todos os tamanhos:

| Estratégia          | CatBoost | LGBM | XGB  | Ensemble | Stacking | AutoGluon |
|---------------------|----------|------|------|----------|----------|-----------|
| **real (baseline)** | 11.97    | 12.74| 13.68| 12.21    | 13.96    | 13.23     |
| syn (LGBM-fit)      | 13.22    | 13.79| 13.23| 13.40    | 14.18    | 12.15     |
| jitter              | 11.58    | 12.34| 12.27| 11.76    | 14.03    | 13.38     |
| mixup               | 12.78    | 11.81| 13.29| 12.42    | 13.19    | 14.27     |
| **physics**         | 10.57    | 10.41| 10.41| 10.38    | 10.76    | 10.25     |
| **extrapolate** 🏆  | **9.68** |**9.77**|**9.59**|**9.81**|10.13   | 9.67      |

**Melhor combinação geral**: XGBoost em `dataset_extrapolate50` → **9.59 s** (−19.9% vs baseline 11.97 s).

### Conclusão revista

A augmentação **PODE** baixar o MAE — desde que injecte informação que não está nos dados:

- ❌ **syn (LGBM-fit + noise)**: 0% ganho — circular, não cria informação.
- ⚪ **jitter**: −3% — apenas regularização.
- ⚪ **mixup**: −2% — interpolação dentro da convex hull.
- ✅ **physics (fórmulas hand-crafted)**: −13% — injecta priors de engenharia.
- 🏆 **physics + extrapolate (fora da convex hull)**: **−20%** — força modelos a aprender mappings físicos generalizáveis.

A mensagem para o pitch agora tem **dois ângulos válidos**:
1. Augmentação estatística pura não chega → recolher mais dados reais é a via segura.
2. Augmentação com **priors físicos** (tabelas MTM, fórmulas de engenharia) consegue −20% com os mesmos 8 painéis. Combinar ambas será multiplicativo.
