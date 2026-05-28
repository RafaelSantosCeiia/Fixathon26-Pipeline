"""Estratégias alternativas de augmentação.

Cada estratégia escreve `data/training/benchmark/dataset_<strategy><n>.parquet`
em formato long (1 linha por (painel, micro-op)), pronto para o
`benchmark_train.py`.

Estratégias:

  physics      — fórmulas de engenharia com constantes FIXAS (não treinadas).
                 Geometria amostrada dentro do intervalo observado.
  extrapolate  — mesmas fórmulas, mas geometria amostrada num intervalo
                 ALARGADO (até ±50% além do real) para forçar extrapolação.
  jitter       — cada "painel sintético" = replicar 1 painel real com ruído
                 leve nas features (~5%) e nas durações (Gaussian σ=3s).
  mixup        — cada "painel sintético" = mistura (α∼Beta(0.4,0.4)) de 2
                 painéis reais; durações também interpoladas linearmente.

Uso:
    python scripts/augment_strategies.py --strategy physics
    python scripts/augment_strategies.py --strategy all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.augment_ecociaf import (  # noqa: E402
    CONT_FEATS, BOOL_FEATS, CAT_FEATS,
)

OUT = ROOT / "data" / "training" / "benchmark"
SIZES = [50, 100, 200, 500, 1000]
SEED = 42
ALL_OPS = list(range(1, 15))


# ---------------------------------------------------------------------------
# 1. PHYSICS — fórmulas de engenharia (constantes hand-crafted)
# ---------------------------------------------------------------------------

def physics_duration(op: int, panel: dict, rng) -> float:
    """Duração estimada por engenharia para 1 micro-op num painel.

    Constantes baseadas em intuição de produção:
      - aparafusar ≈ 1.5s por parafuso × (2 se placagem dupla)
      - cravação ≈ 2.5s por ponto de cravação (≈ num_montantes×num_raias)
      - manuseamento de placa proporcional à área
    """
    h = float(panel["altura_painel_mm"])
    w = float(panel["largura_painel_mm"])
    nm = int(panel["num_montantes"])
    nr = int(panel["num_raias"])
    placas = int(panel["num_placas_por_face"]) or 1
    dupla = bool(panel["placagem_dupla"])
    tem_furos = int(panel["num_furos_raia"]) > 0
    porta = bool(panel["e_porta"])

    perim_mm = 2 * (h + w)
    area_m2 = (h * w) / 1_000_000
    n_profiles = nm + nr
    n_joints = nm * nr  # pontos de clinching
    n_screws_face = int(perim_mm / 200) + 4  # parafuso de 200 em 200mm + cantos
    n_screws_total = n_screws_face * placas * (2 if dupla else 1)

    base = {
        1:  4.0 + 1.8 * n_profiles,
        2:  6.0 + 2.6 * n_profiles,
        3:  9.0 + 1.3 * n_joints + (8.0 if porta else 0),
        4: 10.0 + 6.0 * area_m2,
        5:  6.0 + 2.5 * n_joints,
        6:  9.0 + 7.0 * area_m2 * placas,
        7:  8.0 + 9.0 * area_m2 + (12.0 if tem_furos else 0),
        8: 15.0 + 1.4 * n_screws_total,
        9:  4.0 + 0.8 * n_joints,
        10: 7.0 + 5.0 * area_m2,
        11: 4.0 + (1.8 * n_joints if dupla else 0),
        12: 18.0,
        13: 10.0 + 4.0 * area_m2,
        14: 5.0,
    }[op]

    # Ruído multiplicativo log-normal sigma=0.15 (≈15% var. natural humana)
    return float(max(1.0, base * rng.lognormal(0, 0.15)))


def _sample_geometry(train_real: pd.DataFrame, rng, extrapolate: bool) -> dict:
    """Amostra 1 geometria. Se extrapolate, usa intervalos alargados."""
    # Distribuição de códigos a partir do real
    codes = train_real["codigo_painel"].value_counts(normalize=True)
    code = rng.choice(codes.index, p=codes.values)

    # Para cada feature, observar min/max e tirar uniforme. Se extrapolate,
    # alarga o intervalo em ±50%.
    panel = {"codigo_painel": code}
    expand = 1.5 if extrapolate else 1.0

    sub = train_real[train_real["codigo_painel"] == code]
    if len(sub) < 2:
        sub = train_real

    for c in CONT_FEATS:
        if c.startswith("perimetro"):
            continue
        lo, hi = float(sub[c].min()), float(sub[c].max())
        mid = (lo + hi) / 2
        span = max((hi - lo) / 2, abs(mid) * 0.05) * expand
        v = rng.uniform(mid - span, mid + span)
        if c in ("num_montantes", "num_raias", "num_placas_por_face",
                 "num_furos_raia"):
            mins = {"num_montantes": 2, "num_raias": 1,
                    "num_placas_por_face": 1, "num_furos_raia": 0}
            panel[c] = int(max(mins[c], round(v)))
        elif sub[c].dtype.kind in "iu" or float(sub[c].iloc[0]).is_integer():
            panel[c] = int(max(1, round(v)))
        else:
            panel[c] = float(max(0.01, v))

    # Booleanas: amostra empírico do código
    for c in BOOL_FEATS:
        p = float(sub[c].mean())
        if extrapolate:
            p = np.clip(p + rng.uniform(-0.2, 0.2), 0.05, 0.95)
        panel[c] = bool(rng.random() < p)

    # Perímetros recalculados
    h, w = panel["altura_painel_mm"], panel["largura_painel_mm"]
    perim = 2 * (h + w)
    panel["perimetro_placa_maior_mm"] = int(perim)
    panel["perimetro_placa_total_mm"] = int(
        perim * panel["num_placas_por_face"] * (2 if panel["placagem_dupla"] else 1)
    )
    return panel


def gen_physics(train_real: pd.DataFrame, n_panels: int, rng,
                extrapolate: bool = False) -> list[dict]:
    rows = []
    for i in range(n_panels):
        panel = _sample_geometry(train_real, rng, extrapolate=extrapolate)
        pid = f"{'EXT' if extrapolate else 'PHY'}_{i:04d}"
        for op in ALL_OPS:
            if op == 14 and rng.random() < 0.7:
                continue  # op 14 escassa nos reais
            rows.append({
                **panel, "_panel_id": pid, "micro_op_num": op,
                "duration_sec": physics_duration(op, panel, rng),
            })
    return rows


# ---------------------------------------------------------------------------
# 2. JITTER — replicar obs reais com ruído pequeno
# ---------------------------------------------------------------------------

def gen_jitter(train_real: pd.DataFrame, n_panels: int, rng) -> list[dict]:
    """Gera n_panels "painéis sintéticos" — cada um é uma cópia de um painel
    real com ruído leve nas features contínuas e durações."""
    real_panels = train_real["_panel_id"].unique()
    rows = []
    for i in range(n_panels):
        src_panel = rng.choice(real_panels)
        src = train_real[train_real["_panel_id"] == src_panel]
        pid = f"JIT_{i:04d}"
        # Aplica jitter à 1ª linha (features são iguais entre obs do mesmo painel)
        base = src.iloc[0].to_dict()
        jitter = {}
        for k, v in base.items():
            if k in ("_panel_id", "panel_id", "source", "date",
                     "observation_id", "duration_sec", "micro_op_num"):
                continue
            if isinstance(v, bool) or k in BOOL_FEATS:
                jitter[k] = bool(v) ^ (rng.random() < 0.03)
            elif isinstance(v, str):
                jitter[k] = v
            elif isinstance(v, (int, np.integer)):
                jitter[k] = int(max(0, v + rng.choice([-1, 0, 0, 0, 1])))
            else:
                jitter[k] = float(v * rng.lognormal(0, 0.04))

        # Recalcula perímetros
        h = jitter.get("altura_painel_mm", base["altura_painel_mm"])
        w = jitter.get("largura_painel_mm", base["largura_painel_mm"])
        perim = 2 * (h + w)
        jitter["perimetro_placa_maior_mm"] = int(perim)
        npf = jitter.get("num_placas_por_face", 1)
        dupla = jitter.get("placagem_dupla", False)
        jitter["perimetro_placa_total_mm"] = int(perim * max(1, npf) * (2 if dupla else 1))

        # Para cada obs do painel original, copia duração + ruído gaussiano
        for _, obs in src.iterrows():
            d = float(obs["duration_sec"])
            d_noisy = max(1.0, d + rng.normal(0, max(2.0, d * 0.1)))
            rows.append({
                **jitter, "_panel_id": pid,
                "micro_op_num": int(obs["micro_op_num"]),
                "duration_sec": d_noisy,
            })
    return rows


# ---------------------------------------------------------------------------
# 3. MIXUP — interpolar entre pares de obs reais
# ---------------------------------------------------------------------------

def gen_mixup(train_real: pd.DataFrame, n_panels: int, rng) -> list[dict]:
    """Cada "painel sintético" = mistura de 2 painéis reais com α∼Beta(0.4,0.4).
    Features contínuas interpoladas linearmente; booleanas por amostragem
    binária com prob = α (se ambos têm a flag, fica True; se um tem, p=α)."""
    real_panels = train_real["_panel_id"].unique()
    rows = []
    for i in range(n_panels):
        p1, p2 = rng.choice(real_panels, size=2, replace=False)
        alpha = float(rng.beta(0.4, 0.4))
        s1 = train_real[train_real["_panel_id"] == p1].iloc[0]
        s2 = train_real[train_real["_panel_id"] == p2].iloc[0]
        pid = f"MIX_{i:04d}"

        feats = {}
        for c in CONT_FEATS:
            v = alpha * float(s1[c]) + (1 - alpha) * float(s2[c])
            if c in ("num_montantes", "num_raias", "num_placas_por_face",
                     "num_furos_raia"):
                feats[c] = int(round(v))
            elif float(s1[c]).is_integer() and float(s2[c]).is_integer():
                feats[c] = int(round(v))
            else:
                feats[c] = float(v)
        for c in BOOL_FEATS:
            p = alpha if bool(s1[c]) else 0.0
            p += (1 - alpha) if bool(s2[c]) else 0.0
            feats[c] = bool(rng.random() < p)
        # Código: amostra um dos dois com prob α
        feats["codigo_painel"] = s1["codigo_painel"] if rng.random() < alpha else s2["codigo_painel"]

        # Recalcula perímetros
        h, w = feats["altura_painel_mm"], feats["largura_painel_mm"]
        perim = 2 * (h + w)
        feats["perimetro_placa_maior_mm"] = int(perim)
        feats["perimetro_placa_total_mm"] = int(
            perim * max(1, feats["num_placas_por_face"]) *
            (2 if feats["placagem_dupla"] else 1)
        )

        # Para cada micro-op: interpola durações se ambos têm; senão fallback
        sub1 = train_real[train_real["_panel_id"] == p1].set_index("micro_op_num")
        sub2 = train_real[train_real["_panel_id"] == p2].set_index("micro_op_num")
        common_ops = sub1.index.intersection(sub2.index)
        for op in common_ops:
            d1 = float(sub1.loc[op, "duration_sec"])
            d2 = float(sub2.loc[op, "duration_sec"])
            if isinstance(d1, pd.Series): d1 = float(d1.iloc[0])
            if isinstance(d2, pd.Series): d2 = float(d2.iloc[0])
            d = alpha * d1 + (1 - alpha) * d2
            rows.append({**feats, "_panel_id": pid,
                         "micro_op_num": int(op),
                         "duration_sec": float(d)})
    return rows


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

STRATEGIES = {
    "physics":     lambda tr, n, rng: gen_physics(tr, n, rng, extrapolate=False),
    "extrapolate": lambda tr, n, rng: gen_physics(tr, n, rng, extrapolate=True),
    "jitter":      gen_jitter,
    "mixup":       gen_mixup,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=list(STRATEGIES.keys()) + ["all"],
                    default="all")
    args = ap.parse_args()

    train_real = pd.read_parquet(OUT / "train_real.parquet")
    print(f"📥 train_real: {len(train_real)} obs, "
          f"{train_real['_panel_id'].nunique()} painéis")

    strategies = list(STRATEGIES) if args.strategy == "all" else [args.strategy]
    for strat in strategies:
        print(f"\n=== Estratégia: {strat} ===")
        gen_fn = STRATEGIES[strat]
        for n in SIZES:
            out_path = OUT / f"dataset_{strat}{n}.parquet"
            if out_path.exists():
                print(f"⏭  {out_path.name}")
                continue
            rng = np.random.default_rng(SEED + n + hash(strat) % 10000)
            syn_rows = gen_fn(train_real, n, rng)
            syn_df = pd.DataFrame(syn_rows)
            combined = pd.concat([train_real, syn_df], ignore_index=True)
            combined.to_parquet(out_path, index=False)
            print(f"✅ {out_path.name}  (n={len(combined)}, sintéticos={len(syn_df)})")


if __name__ == "__main__":
    main()
