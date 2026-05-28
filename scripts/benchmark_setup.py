"""Setup do benchmark: cria holdout fixo + datasets sintéticos.

Corre uma vez. Resultado fica em `data/training/benchmark/` e é idempotente
— se já existir o ficheiro alvo, salta. Para forçar recomputar, apaga o
ficheiro primeiro.

Holdout (nunca em treino):
  - ECO_PCT01K, ECO_PG02K (2 painéis ECOCIAF reais)
  - PCK01K, PG03K (2 painéis PICUA — extremos do dataset)

Datasets:
  dataset_real      → 8 painéis PICUA reais (~120 obs)
  dataset_syn50     → real + 50 sintéticos (mesma base + ruído via LGBM por op)
  dataset_syn100    → real + 100
  dataset_syn200    → real + 200
  dataset_syn500    → real + 500
  dataset_syn1000   → real + 1000
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.augment_ecociaf import (  # noqa: E402
    _load_real_wide, _wide_to_long,
    fit_duration_models, generate_synthetic,
)

OUT = ROOT / "data" / "training" / "benchmark"
OUT.mkdir(parents=True, exist_ok=True)

HOLDOUT_PANELS = ["ECO_PCT01K", "ECO_PG02K", "PCK01K", "PG03K"]
SIZES = [50, 100, 200, 500, 1000]
SEED = 42


def main():
    real_wide = _load_real_wide()
    real_long = _wide_to_long(real_wide)
    print(f"📥 Reais: {real_long['_panel_id'].nunique()} painéis, "
          f"{len(real_long)} observações")

    available = set(real_long["_panel_id"].unique())
    missing = [p for p in HOLDOUT_PANELS if p not in available]
    if missing:
        raise SystemExit(f"❌ holdout panels não encontrados: {missing}")

    mask = real_long["_panel_id"].isin(HOLDOUT_PANELS)
    holdout = real_long[mask].reset_index(drop=True)
    train_real = real_long[~mask].reset_index(drop=True)

    print(f"   holdout: {sorted(holdout['_panel_id'].unique())} "
          f"({len(holdout)} obs)")
    print(f"   train_real: {sorted(train_real['_panel_id'].unique())} "
          f"({len(train_real)} obs)")

    # Persistir
    p_holdout = OUT / "holdout.parquet"
    p_train_real = OUT / "train_real.parquet"
    holdout.to_parquet(p_holdout, index=False)
    train_real.to_parquet(p_train_real, index=False)
    print(f"✅ {p_holdout.name}, {p_train_real.name}")

    # Dataset "real" = só train_real
    p_real = OUT / "dataset_real.parquet"
    if not p_real.exists():
        train_real.to_parquet(p_real, index=False)
        print(f"✅ {p_real.name}  (n={len(train_real)})")
    else:
        print(f"⏭  {p_real.name} já existe")

    # Modelos de duração treinados APENAS no train_real (sem holdout!)
    print("\n🧠 A treinar modelos de duração (sem holdout) …")
    models = fit_duration_models(train_real, seed=SEED)

    rng_base = np.random.default_rng(SEED)
    for n in SIZES:
        out_path = OUT / f"dataset_syn{n}.parquet"
        if out_path.exists():
            print(f"⏭  {out_path.name} já existe")
            continue
        rng = np.random.default_rng(SEED + n)
        _, syn_long = generate_synthetic(train_real, models, n, rng)
        syn_df = pd.DataFrame(syn_long)
        # Renomear _panel_id → panel_id para consistência? Mantemos _panel_id
        # para o treinador alinhar com train_real.
        combined = pd.concat([train_real, syn_df], ignore_index=True)
        combined.to_parquet(out_path, index=False)
        print(f"✅ {out_path.name}  (n={len(combined)}, sintéticos={len(syn_df)})")

    print("\n✨ Setup completo.")
    print(f"📁 {OUT}")


if __name__ == "__main__":
    main()
