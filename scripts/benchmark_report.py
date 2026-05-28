"""Lê results.csv e gera report.html auto-contido com gráficos.

Uso:
    python scripts/benchmark_report.py
    open data/training/benchmark/report.html
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "training" / "benchmark"
RESULTS_CSV = OUT / "results.csv"
REPORT = OUT / "report.html"

_SIZES = [50, 100, 200, 500, 1000]
STRATEGIES = ["syn", "physics", "extrapolate", "jitter", "mixup"]
STRATEGY_LABELS = {
    "syn":         "LGBM-fit + noise",
    "physics":     "Physics (interp.)",
    "extrapolate": "Physics + extrapolate",
    "jitter":      "Jitter (real ± ruído)",
    "mixup":       "Mixup (interp. real)",
}
STRATEGY_COLORS = {
    "syn":         "#aaaaaa",
    "physics":     "#2ca02c",
    "extrapolate": "#1f77b4",
    "jitter":      "#ff7f0e",
    "mixup":       "#9467bd",
}
DATASET_ORDER = ["dataset_real"]
DATASET_LABELS = {"dataset_real": "Real (n=8)"}
N_SYN = {"dataset_real": 0}
DATASET_STRAT = {"dataset_real": "real"}
for s in STRATEGIES:
    for n in _SIZES:
        d = f"dataset_{s}{n}"
        DATASET_ORDER.append(d)
        DATASET_LABELS[d] = f"+{n} {STRATEGY_LABELS[s]}"
        N_SYN[d] = n
        DATASET_STRAT[d] = s
MODEL_ORDER = ["catboost", "lightgbm", "xgboost", "ensemble", "stacking", "autogluon"]
MODEL_COLORS = {
    "catboost":  "#1f77b4",
    "lightgbm":  "#ff7f0e",
    "xgboost":   "#2ca02c",
    "ensemble":  "#d62728",
    "stacking":  "#9467bd",
    "autogluon": "#8c564b",
}


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def plot_learning_curve(df: pd.DataFrame) -> str:
    """Para o melhor modelo (CatBoost por defeito), mostra a curva por estratégia."""
    fig, ax = plt.subplots(figsize=(11, 6))
    df = df.copy()
    df["strategy"] = df["dataset"].map(DATASET_STRAT)
    df["n_syn"] = df["dataset"].map(N_SYN)

    # Para cada (modelo, estratégia, n_syn), tira o melhor (no caso só há 1).
    # Para a curva, tomar o MÍNIMO entre modelos por (estratégia, n_syn) — i.e.,
    # melhor modelo para cada combinação.
    best = df.groupby(["strategy", "n_syn"])["mae_sec"].min().reset_index()
    real_mae = float(df[df["dataset"] == "dataset_real"]["mae_sec"].min())
    ax.axhline(real_mae, color="black", linestyle="--", alpha=0.6,
               label=f"Real only ({real_mae:.2f}s)")
    for strat in STRATEGIES:
        sub = best[best["strategy"] == strat].sort_values("n_syn")
        if sub.empty: continue
        ax.plot(sub["n_syn"], sub["mae_sec"], marker="o", linewidth=2.2,
                label=STRATEGY_LABELS[strat],
                color=STRATEGY_COLORS.get(strat, "gray"))
    ax.set_xlabel("Nº painéis sintéticos adicionados ao treino")
    ax.set_ylabel("MAE no holdout (segundos)  —  melhor modelo")
    ax.set_title("Curva de aprendizagem por estratégia (melhor modelo por ponto)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xticks(_SIZES)
    return _fig_to_b64(fig)


def plot_strategy_summary(df: pd.DataFrame) -> str:
    """Bar chart: melhor MAE por estratégia (qualquer modelo, qualquer tamanho)."""
    df = df.copy()
    df["strategy"] = df["dataset"].map(DATASET_STRAT)
    best = df.groupby("strategy")["mae_sec"].min().reset_index()
    order = ["real"] + STRATEGIES
    best = best.set_index("strategy").reindex(order).reset_index().dropna()
    labels = ["Real only" if s == "real" else STRATEGY_LABELS[s]
              for s in best["strategy"]]
    colors = ["black" if s == "real" else STRATEGY_COLORS.get(s, "gray")
              for s in best["strategy"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, best["mae_sec"], color=colors)
    real_mae = float(best[best["strategy"] == "real"]["mae_sec"].iloc[0])
    for bar, v in zip(bars, best["mae_sec"]):
        delta = (real_mae - v) / real_mae * 100
        tag = f"{v:.2f}s" + (f"\n{delta:+.1f}%" if delta != 0 else "")
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.15, tag,
                ha="center", va="bottom", fontsize=9)
    ax.axhline(real_mae, color="black", linestyle="--", alpha=0.4)
    ax.set_ylabel("Melhor MAE (s)")
    ax.set_title("Comparação de estratégias de augmentação — melhor combinação")
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=15, ha="right")
    return _fig_to_b64(fig)


def plot_heatmap(df: pd.DataFrame) -> str:
    pivot = df.pivot_table(index="model", columns="dataset", values="mae_sec")
    pivot = pivot.reindex(MODEL_ORDER).dropna(how="all")
    pivot = pivot[[c for c in DATASET_ORDER if c in pivot.columns]]
    fig, ax = plt.subplots(figsize=(10, max(3, 0.6 * len(pivot))))
    im = ax.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([DATASET_LABELS[c] for c in pivot.columns],
                       rotation=20, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="black", fontsize=10)
    fig.colorbar(im, label="MAE (segundos)")
    ax.set_title("MAE por (modelo × dataset)")
    return _fig_to_b64(fig)


def plot_ranking(df: pd.DataFrame) -> str:
    best = df.groupby("model")["mae_sec"].min().sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(best))))
    colors = [MODEL_COLORS.get(m, "gray") for m in best.index]
    ax.barh(best.index, best.values, color=colors)
    for i, v in enumerate(best.values):
        ax.text(v + 0.05, i, f"{v:.2f}s", va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Melhor MAE (segundos)")
    ax.set_title("Ranking — melhor MAE de cada modelo (sobre todos os datasets)")
    ax.grid(alpha=0.3, axis="x")
    return _fig_to_b64(fig)


def plot_speed(df: pd.DataFrame) -> str:
    pivot = df.pivot_table(index="model", columns="dataset",
                           values="elapsed_sec", aggfunc="mean")
    pivot = pivot.reindex(MODEL_ORDER).dropna(how="all")
    pivot = pivot[[c for c in DATASET_ORDER if c in pivot.columns]]
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax, width=0.85,
               color=[plt.cm.viridis(i / len(pivot.columns))
                      for i in range(len(pivot.columns))])
    ax.set_ylabel("Tempo de treino (segundos)")
    ax.set_title("Custo computacional por (modelo × dataset)")
    ax.set_xticklabels(pivot.index, rotation=0)
    ax.legend([DATASET_LABELS[c] for c in pivot.columns],
              loc="upper left", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.set_yscale("log")
    return _fig_to_b64(fig)


HTML = """<!DOCTYPE html>
<html lang="pt"><head><meta charset="utf-8">
<title>Benchmark ECOCIAF — Augmentação Sintética</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif;
        max-width: 1100px; margin: 2em auto; padding: 0 1em; color: #222; }}
h1 {{ border-bottom: 3px solid #1f77b4; padding-bottom: .3em; }}
h2 {{ margin-top: 2em; color: #1f77b4; }}
img {{ max-width: 100%; height: auto; display: block; margin: 1em auto;
       border: 1px solid #ddd; border-radius: 6px; }}
table {{ border-collapse: collapse; margin: 1em 0; font-size: 0.95em; }}
th, td {{ border: 1px solid #ccc; padding: 6px 12px; text-align: right; }}
th {{ background: #f4f4f8; }}
.best {{ background: #d5f5d5; font-weight: bold; }}
.summary {{ background: #fffae0; padding: 1em 1.2em; border-radius: 8px;
            border-left: 5px solid #f2b800; margin: 1.5em 0; }}
.caveat {{ background: #fde8e8; padding: 1em 1.2em; border-radius: 8px;
           border-left: 5px solid #d62728; margin: 1.5em 0; }}
code {{ background: #f4f4f8; padding: 1px 5px; border-radius: 3px; }}
</style></head><body>

<h1>Benchmark de Augmentação Sintética — Projeto ECOCIAF</h1>

<p><b>Objetivo:</b> medir se gerar painéis sintéticos a partir das observações
reais permite reduzir o MAE de previsão de duração por micro-tarefa.</p>

<h2>Setup experimental</h2>
<ul>
  <li><b>Holdout fixo:</b> 4 painéis (<code>ECO_PCT01K</code>, <code>ECO_PG02K</code>,
      <code>PCK01K</code>, <code>PG03K</code>) — nunca usados em treino nem
      na geração sintética.</li>
  <li><b>Base real:</b> 8 painéis PICUA (~106 observações).</li>
  <li><b>Sintéticos:</b> 50, 100, 200, 500, 1000 painéis gerados via LightGBM
      por micro-op + ruído gaussiano (σ = std dos resíduos).</li>
  <li><b>Modelos:</b> CatBoost, LightGBM, XGBoost, Ensemble (média),
      Stacking (Ridge sobre OOF), AutoGluon (medium_quality, 60s).</li>
  <li><b>Métrica:</b> MAE no holdout (segundos por micro-tarefa).</li>
</ul>

<div class="summary">
<b>📊 Headline:</b> {headline}
</div>

<h2>1. Comparação de estratégias (resumo)</h2>
<img src="data:image/png;base64,{strategy_summary}">

<h2>2. Curva de aprendizagem por estratégia</h2>
<img src="data:image/png;base64,{learning_curve}">

<h2>3. MAE por (modelo × dataset)</h2>
<img src="data:image/png;base64,{heatmap}">

<h2>4. Melhor MAE por modelo</h2>
<img src="data:image/png;base64,{ranking}">

<h2>5. Custo computacional</h2>
<img src="data:image/png;base64,{speed}">

<h2>6. Tabela completa</h2>
{table}

<div class="caveat">
<b>⚠ Caveat metodológico:</b> os painéis sintéticos são gerados por modelos
treinados no mesmo conjunto real (sem holdout). Não criam <i>informação</i>
nova — apenas regularizam o aprendizado. Se o MAE não baixa significativamente
com mais sintéticos, é evidência de que <b>painéis reais adicionais</b> (e
não sintéticos) é o que destranca melhorias.
</div>

<p style="color:#888; font-size:.9em; margin-top:3em;">
Gerado em {timestamp}. Resultados em <code>data/training/benchmark/results.csv</code>.
</p>

</body></html>
"""


def make_html(df: pd.DataFrame) -> str:
    # Headline: melhor modelo + ganho vs baseline
    best_row = df.loc[df["mae_sec"].idxmin()]
    real_rows = df[df["dataset"] == "dataset_real"]
    baseline = real_rows["mae_sec"].min() if not real_rows.empty else float("nan")
    delta = (baseline - best_row["mae_sec"]) / baseline * 100 if baseline else 0

    headline = (f"Melhor combinação: <b>{best_row['model']}</b> em "
                f"<b>{DATASET_LABELS[best_row['dataset']]}</b> → "
                f"MAE = <b>{best_row['mae_sec']:.2f}s</b> "
                f"(vs {baseline:.2f}s no real-only → {delta:+.1f}%).")

    # Tabela
    pivot = df.pivot_table(index="model", columns="dataset",
                           values="mae_sec").reindex(MODEL_ORDER)
    pivot = pivot[[c for c in DATASET_ORDER if c in pivot.columns]]
    # Marcar mínimo por linha
    rows_html = []
    rows_html.append("<tr><th>Modelo</th>" +
                     "".join(f"<th>{DATASET_LABELS[c]}</th>"
                             for c in pivot.columns) + "</tr>")
    for model in pivot.index:
        if pivot.loc[model].isna().all(): continue
        best_col = pivot.loc[model].idxmin()
        cells = []
        for c in pivot.columns:
            v = pivot.loc[model, c]
            if pd.isna(v): cells.append("<td>—</td>")
            else:
                cls = ' class="best"' if c == best_col else ""
                cells.append(f"<td{cls}>{v:.2f}s</td>")
        rows_html.append(f"<tr><td><b>{model}</b></td>{''.join(cells)}</tr>")
    table = "<table>" + "".join(rows_html) + "</table>"

    return HTML.format(
        headline=headline,
        strategy_summary=plot_strategy_summary(df),
        learning_curve=plot_learning_curve(df),
        heatmap=plot_heatmap(df),
        ranking=plot_ranking(df),
        speed=plot_speed(df),
        table=table,
        timestamp=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    )


def main():
    if not RESULTS_CSV.exists():
        sys.exit("❌ results.csv não existe. Corre benchmark_train.py primeiro.")
    df = pd.read_csv(RESULTS_CSV)
    print(f"📊 {len(df)} linhas no results.csv")
    REPORT.write_text(make_html(df))
    print(f"✅ {REPORT}")


if __name__ == "__main__":
    main()
