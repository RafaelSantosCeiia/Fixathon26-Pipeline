"""Treina 1 (dataset, modelo) e adiciona resultado a results.csv.

Idempotente: se a linha (dataset, modelo) já existir no CSV, salta. Permite
correr incrementalmente em várias sessões.

Uso:
    # Correr 1 combinação:
    python scripts/benchmark_train.py --dataset dataset_syn200 --model catboost

    # Correr TODAS as combinações em falta:
    python scripts/benchmark_train.py --all

    # Correr todas para um modelo específico:
    python scripts/benchmark_train.py --all --only-model autogluon

    # Forçar re-treino (ignora linhas existentes):
    python scripts/benchmark_train.py --all --force

Modelos disponíveis:
    catboost, lightgbm, xgboost, ensemble, stacking, autogluon
"""
from __future__ import annotations

import argparse
import time
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.augment_ecociaf import (  # noqa: E402
    CONT_FEATS, BOOL_FEATS, CAT_FEATS,
)

OUT = ROOT / "data" / "training" / "benchmark"
RESULTS_CSV = OUT / "results.csv"

_SIZES = [50, 100, 200, 500, 1000]
DATASETS = (
    ["dataset_real"]
    + [f"dataset_syn{n}" for n in _SIZES]
    + [f"dataset_physics{n}" for n in _SIZES]
    + [f"dataset_extrapolate{n}" for n in _SIZES]
    + [f"dataset_jitter{n}" for n in _SIZES]
    + [f"dataset_mixup{n}" for n in _SIZES]
    + [f"dataset_human{n}" for n in _SIZES]
)
MODELS = ["catboost", "lightgbm", "xgboost", "ensemble", "stacking", "autogluon"]
FEATS = CONT_FEATS + BOOL_FEATS + CAT_FEATS + ["micro_op_num"]


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def _prep_xy(train_df, test_df, encode: bool):
    Xtr = train_df[FEATS].copy()
    Xte = test_df[FEATS].copy()
    for c in BOOL_FEATS + CAT_FEATS:
        Xtr[c] = Xtr[c].astype(str)
        Xte[c] = Xte[c].astype(str)
    if encode:
        Xtr = pd.get_dummies(Xtr, columns=BOOL_FEATS + CAT_FEATS)
        Xte = pd.get_dummies(Xte, columns=BOOL_FEATS + CAT_FEATS)
        for c in Xtr.columns:
            if c not in Xte.columns: Xte[c] = 0
        Xte = Xte[Xtr.columns]
    ytr = train_df["duration_sec"].to_numpy()
    yte = test_df["duration_sec"].to_numpy()
    return Xtr, ytr, Xte, yte


def _cat_cols():
    return BOOL_FEATS + CAT_FEATS


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------

def train_catboost(train_df, test_df, seed=42):
    from catboost import CatBoostRegressor
    Xtr, ytr, Xte, yte = _prep_xy(train_df, test_df, encode=False)
    m = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05,
                          l2_leaf_reg=3.0, loss_function="MAE",
                          random_seed=seed, verbose=False)
    m.fit(Xtr, ytr, cat_features=_cat_cols())
    pred = m.predict(Xte)
    return mean_absolute_error(yte, pred), pred


def train_lightgbm(train_df, test_df, seed=42):
    from lightgbm import LGBMRegressor
    Xtr, ytr, Xte, yte = _prep_xy(train_df, test_df, encode=True)
    m = LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                      num_leaves=16, min_child_samples=3, verbose=-1,
                      random_state=seed, objective="regression_l1")
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    return mean_absolute_error(yte, pred), pred


def train_xgboost(train_df, test_df, seed=42):
    from xgboost import XGBRegressor
    Xtr, ytr, Xte, yte = _prep_xy(train_df, test_df, encode=True)
    m = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                     reg_alpha=1.0, reg_lambda=1.0, min_child_weight=2,
                     random_state=seed, objective="reg:absoluteerror",
                     verbosity=0)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    return mean_absolute_error(yte, pred), pred


def train_ensemble(train_df, test_df, seed=42):
    _, p_cb = train_catboost(train_df, test_df, seed)
    _, p_lg = train_lightgbm(train_df, test_df, seed)
    _, p_xg = train_xgboost(train_df, test_df, seed)
    avg = np.mean([p_cb, p_lg, p_xg], axis=0)
    yte = test_df["duration_sec"].to_numpy()
    return mean_absolute_error(yte, avg), avg


def train_stacking(train_df, test_df, seed=42):
    """Out-of-fold predictions dos 3 boosters → Ridge meta-learner."""
    from sklearn.model_selection import KFold
    from sklearn.linear_model import Ridge
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    n = len(train_df)
    kf = KFold(n_splits=min(5, n), shuffle=True, random_state=seed)
    oof = np.zeros((n, 3))
    ytr_full = train_df["duration_sec"].to_numpy()

    Xtr_raw = train_df[FEATS].copy()
    Xte_raw = test_df[FEATS].copy()
    for c in BOOL_FEATS + CAT_FEATS:
        Xtr_raw[c] = Xtr_raw[c].astype(str)
        Xte_raw[c] = Xte_raw[c].astype(str)
    # Para LGBM/XGB precisamos de dummies; CatBoost usa raw
    Xtr_enc = pd.get_dummies(Xtr_raw, columns=BOOL_FEATS + CAT_FEATS)
    Xte_enc = pd.get_dummies(Xte_raw, columns=BOOL_FEATS + CAT_FEATS)
    for c in Xtr_enc.columns:
        if c not in Xte_enc.columns: Xte_enc[c] = 0
    Xte_enc = Xte_enc[Xtr_enc.columns]

    for tr, va in kf.split(Xtr_raw):
        cb = CatBoostRegressor(iterations=200, depth=4, learning_rate=0.05,
                               loss_function="MAE", random_seed=seed,
                               verbose=False)
        cb.fit(Xtr_raw.iloc[tr], ytr_full[tr], cat_features=_cat_cols())
        oof[va, 0] = cb.predict(Xtr_raw.iloc[va])
        lg = LGBMRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                           num_leaves=12, min_child_samples=3, verbose=-1,
                           random_state=seed, objective="regression_l1")
        lg.fit(Xtr_enc.iloc[tr], ytr_full[tr])
        oof[va, 1] = lg.predict(Xtr_enc.iloc[va])
        xg = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                          random_state=seed, objective="reg:absoluteerror",
                          verbosity=0)
        xg.fit(Xtr_enc.iloc[tr], ytr_full[tr])
        oof[va, 2] = xg.predict(Xtr_enc.iloc[va])

    meta = Ridge(alpha=1.0, positive=True)
    meta.fit(oof, ytr_full)

    # Treinar bases no conjunto todo para prever holdout
    cb = CatBoostRegressor(iterations=200, depth=4, learning_rate=0.05,
                           loss_function="MAE", random_seed=seed, verbose=False)
    cb.fit(Xtr_raw, ytr_full, cat_features=_cat_cols())
    lg = LGBMRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                       num_leaves=12, min_child_samples=3, verbose=-1,
                       random_state=seed, objective="regression_l1")
    lg.fit(Xtr_enc, ytr_full)
    xg = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                      random_state=seed, objective="reg:absoluteerror",
                      verbosity=0)
    xg.fit(Xtr_enc, ytr_full)

    base_preds = np.column_stack([
        cb.predict(Xte_raw), lg.predict(Xte_enc), xg.predict(Xte_enc),
    ])
    pred = meta.predict(base_preds)
    yte = test_df["duration_sec"].to_numpy()
    return mean_absolute_error(yte, pred), pred


def train_autogluon(train_df, test_df, seed=42, time_limit=120):
    from autogluon.tabular import TabularPredictor
    tr = train_df[FEATS + ["duration_sec"]].copy()
    te = test_df[FEATS].copy()
    for c in BOOL_FEATS + CAT_FEATS:
        tr[c] = tr[c].astype(str)
        te[c] = te[c].astype(str)
    pdir = OUT / f"autogluon_tmp_{int(time.time())}"
    predictor = TabularPredictor(
        label="duration_sec", problem_type="regression",
        eval_metric="mean_absolute_error", path=str(pdir), verbosity=0,
    ).fit(tr, time_limit=time_limit, presets="medium_quality")
    pred = predictor.predict(te).to_numpy()
    yte = test_df["duration_sec"].to_numpy()
    return mean_absolute_error(yte, pred), pred


TRAINERS = {
    "catboost": train_catboost,
    "lightgbm": train_lightgbm,
    "xgboost":  train_xgboost,
    "ensemble": train_ensemble,
    "stacking": train_stacking,
    "autogluon": train_autogluon,
}


# ---------------------------------------------------------------------------
# CSV append
# ---------------------------------------------------------------------------

def _load_results() -> pd.DataFrame:
    if RESULTS_CSV.exists():
        return pd.read_csv(RESULTS_CSV)
    return pd.DataFrame(columns=["dataset", "model", "mae_sec",
                                 "n_train_rows", "elapsed_sec", "timestamp"])


def _append_result(row: dict) -> None:
    df = _load_results()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(RESULTS_CSV, index=False)


def _already_done(dataset: str, model: str) -> bool:
    df = _load_results()
    return ((df["dataset"] == dataset) & (df["model"] == model)).any()


# ---------------------------------------------------------------------------
# Run single
# ---------------------------------------------------------------------------

def run_one(dataset: str, model: str, force: bool = False) -> None:
    if not force and _already_done(dataset, model):
        print(f"⏭  {dataset} × {model} — já existe")
        return
    p = OUT / f"{dataset}.parquet"
    h = OUT / "holdout.parquet"
    train_df = pd.read_parquet(p)
    test_df = pd.read_parquet(h)

    print(f"🏃 {dataset} × {model}  (treino n={len(train_df)})")
    t0 = time.time()
    trainer = TRAINERS[model]
    try:
        mae, _ = trainer(train_df, test_df)
    except Exception as e:
        print(f"   ❌ erro: {e}")
        return
    elapsed = time.time() - t0
    print(f"   ✅ MAE = {mae:.2f}s   ({elapsed:.1f}s)")
    _append_result({
        "dataset": dataset, "model": model, "mae_sec": float(mae),
        "n_train_rows": int(len(train_df)), "elapsed_sec": float(elapsed),
        "timestamp": pd.Timestamp.now().isoformat(),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only-model", choices=MODELS)
    ap.add_argument("--only-dataset", choices=DATASETS)
    ap.add_argument("--skip-model", choices=MODELS,
                    help="Salta este modelo (ex: autogluon para correr só os rápidos)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.all:
        datasets = [args.only_dataset] if args.only_dataset else DATASETS
        models = [args.only_model] if args.only_model else MODELS
        if args.skip_model:
            models = [m for m in models if m != args.skip_model]
        for d in datasets:
            for m in models:
                run_one(d, m, force=args.force)
    elif args.dataset and args.model:
        run_one(args.dataset, args.model, force=args.force)
    else:
        ap.error("usa --all OU (--dataset E --model)")


if __name__ == "__main__":
    main()
