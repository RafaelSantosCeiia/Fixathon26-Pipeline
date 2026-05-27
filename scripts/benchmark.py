"""Benchmark several regressors on training_tasks.parquet.

Models compared:
  - CatBoost (native categorical support)
  - LightGBM (native categorical support via pandas category dtype)
  - XGBoost (target-encoded categoricals)
  - sklearn HistGradientBoosting (native categorical support)
  - sklearn RandomForest
  - sklearn Ridge (linear baseline)

CV: GroupKFold by op_producao, since rows from the same production order are
not independent (they share all panel-level features). Random splits would
leak and inflate scores.

Each model is wrapped in a small Optuna search (default 30 trials).
The best model (lowest mean MAE across folds) is refit on the full dataset
and saved to data/training/best_model/.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/training/training_tasks.parquet"
FEATURES_PATH = ROOT / "data/features/panel_task_features.parquet"
OUT_DIR = ROOT / "data/training/benchmark"

CATEGORICAL = ["panel_id", "panel_tipo", "categoria", "op_id", "cladding_material"]
NUMERICAL = ["op_order", "largura_mm", "altura_mm", "espessura_mm", "area_m2",
             "bom_n_items", "bom_total_qtd", "num_operacoes"]
TARGET = "target_duration_sec"


def load_data() -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    df = pd.read_parquet(TRAIN_PATH)
    feats = pd.read_parquet(FEATURES_PATH)
    df = df.reset_index(drop=True)
    feats = feats.reset_index(drop=True)
    if len(df) != len(feats):
        raise RuntimeError(
            f"training_tasks ({len(df)}) and panel_task_features ({len(feats)}) "
            f"row counts differ — they should align row-by-row."
        )
    X = df[CATEGORICAL + NUMERICAL].copy()
    y = df[TARGET].astype(float)
    groups = feats["op_producao"].values
    return X, y, groups


def _scores(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-3, None))) * 100),
    }


def cv_score(make_model: Callable[[], Any],
             X: pd.DataFrame, y: pd.Series, groups: np.ndarray,
             cat_pipeline: str) -> dict[str, float]:
    """Run GroupKFold CV. `cat_pipeline` selects how categoricals are passed
    to the underlying model (catboost / lightgbm / xgboost / sklearn-native /
    sklearn-onehot / sklearn-ordinal).
    """
    gkf = GroupKFold(n_splits=5)
    fold_scores = []
    for tr, te in gkf.split(X, y, groups):
        Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
        ytr, yte = y.iloc[tr], y.iloc[te]
        model = make_model()

        if cat_pipeline == "catboost":
            model.fit(Xtr, ytr, cat_features=CATEGORICAL)
            pred = model.predict(Xte)
        elif cat_pipeline == "lightgbm":
            for c in CATEGORICAL:
                Xtr[c] = Xtr[c].astype("category")
                Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)
            model.fit(Xtr, ytr, categorical_feature=CATEGORICAL)
            pred = model.predict(Xte)
        elif cat_pipeline == "xgboost":
            for c in CATEGORICAL:
                Xtr[c] = Xtr[c].astype("category")
                Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
        else:
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)

        fold_scores.append(_scores(yte.values, pred))

    return {
        k: float(np.mean([fs[k] for fs in fold_scores]))
        for k in fold_scores[0]
    }


# ---- model factories with Optuna ----------------------------------------


def tune_catboost(X, y, groups, n_trials=30):
    from catboost import CatBoostRegressor

    def make(params):
        return CatBoostRegressor(verbose=0, allow_writing_files=False,
                                 random_seed=42, **params)

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 200, 1500),
            "depth": trial.suggest_int("depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
        return cv_score(lambda: make(params), X, y, groups, "catboost")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "catboost")
    return {"name": "catboost", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "catboost"}


def tune_lightgbm(X, y, groups, n_trials=30):
    from lightgbm import LGBMRegressor

    def make(params):
        return LGBMRegressor(random_state=42, verbose=-1, **params)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 2, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        return cv_score(lambda: make(params), X, y, groups, "lightgbm")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "lightgbm")
    return {"name": "lightgbm", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "lightgbm"}


def tune_xgboost(X, y, groups, n_trials=30):
    from xgboost import XGBRegressor

    def make(params):
        return XGBRegressor(random_state=42, verbosity=0, tree_method="hist",
                            enable_categorical=True, **params)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        return cv_score(lambda: make(params), X, y, groups, "xgboost")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "xgboost")
    return {"name": "xgboost", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "xgboost"}


def tune_hgb(X, y, groups, n_trials=30):
    """sklearn HistGradientBoosting with native categorical support."""

    def make(params):
        pre = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             CATEGORICAL),
            ("num", "passthrough", NUMERICAL),
        ])
        cat_mask = [True] * len(CATEGORICAL) + [False] * len(NUMERICAL)
        return Pipeline([
            ("pre", pre),
            ("hgb", HistGradientBoostingRegressor(
                random_state=42, categorical_features=cat_mask, **params)),
        ])

    def objective(trial):
        params = {
            "max_iter": trial.suggest_int("max_iter", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 30),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True),
        }
        return cv_score(lambda: make(params), X, y, groups, "sklearn")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "sklearn")
    return {"name": "hist_gradient_boosting", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "sklearn"}


def tune_extratrees(X, y, groups, n_trials=30):

    def make(params):
        pre = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             CATEGORICAL),
            ("num", "passthrough", NUMERICAL),
        ])
        return Pipeline([
            ("pre", pre),
            ("et", ExtraTreesRegressor(random_state=42, n_jobs=-1, **params)),
        ])

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "max_depth": trial.suggest_int("max_depth", 4, 25),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
        return cv_score(lambda: make(params), X, y, groups, "sklearn")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "sklearn")
    return {"name": "extra_trees", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "sklearn"}


def tune_gbr(X, y, groups, n_trials=30):
    """sklearn GradientBoostingRegressor (different impl from HGB)."""

    def make(params):
        pre = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             CATEGORICAL),
            ("num", "passthrough", NUMERICAL),
        ])
        return Pipeline([
            ("pre", pre),
            ("gbr", GradientBoostingRegressor(random_state=42, **params)),
        ])

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        return cv_score(lambda: make(params), X, y, groups, "sklearn")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "sklearn")
    return {"name": "gradient_boosting", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "sklearn"}


def tune_rf(X, y, groups, n_trials=20):

    def make(params):
        pre = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             CATEGORICAL),
            ("num", "passthrough", NUMERICAL),
        ])
        return Pipeline([
            ("pre", pre),
            ("rf", RandomForestRegressor(random_state=42, n_jobs=-1, **params)),
        ])

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
        return cv_score(lambda: make(params), X, y, groups, "sklearn")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "sklearn")
    return {"name": "random_forest", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "sklearn"}


def tune_ridge(X, y, groups, n_trials=15):

    def make(params):
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERICAL),
        ])
        return Pipeline([("pre", pre), ("ridge", Ridge(random_state=42, **params))])

    def objective(trial):
        params = {"alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}
        return cv_score(lambda: make(params), X, y, groups, "sklearn")["mae"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    scores = cv_score(lambda: make(best), X, y, groups, "sklearn")
    return {"name": "ridge", "best_params": best, "scores": scores,
            "make": lambda: make(best), "cat_pipeline": "sklearn"}


def evaluate_autogluon(X, y, groups, time_per_fold=90):
    """AutoGluon CV via manual GroupKFold. AutoGluon runs its own internal
    HPO (lightgbm/catboost/xgboost/RF/NN with bagging) per fold, capped by
    `time_per_fold` seconds.
    """
    from autogluon.tabular import TabularPredictor

    df = X.copy()
    df[TARGET] = y.values
    gkf = GroupKFold(n_splits=5)
    fold_scores = []
    import tempfile, shutil
    for tr, te in gkf.split(df, df[TARGET], groups):
        tmp = tempfile.mkdtemp(prefix="ag_")
        try:
            predictor = TabularPredictor(
                label=TARGET, problem_type="regression",
                eval_metric="mean_absolute_error", path=tmp, verbosity=0,
            )
            predictor.fit(
                train_data=df.iloc[tr],
                presets="best_quality",
                time_limit=time_per_fold,
            )
            preds = predictor.predict(df.iloc[te].drop(columns=[TARGET]))
            fold_scores.append(_scores(df.iloc[te][TARGET].values, preds.values))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    scores = {k: float(np.mean([fs[k] for fs in fold_scores])) for k in fold_scores[0]}
    return {"name": "autogluon", "best_params": {"preset": "best_quality",
                                                  "time_per_fold": time_per_fold},
            "scores": scores, "make": None, "cat_pipeline": "autogluon"}


def evaluate_stacking(X, y, groups, base_results):
    """Stack the top base estimators (sklearn-pipeline only, to keep
    categorical handling uniform) with Ridge as the final layer."""
    # use sklearn-pipeline base models for clean stacking
    candidates = [r for r in base_results if r["cat_pipeline"] == "sklearn"
                  and r["name"] != "ridge"]
    candidates.sort(key=lambda r: r["scores"]["mae"])
    top = candidates[:4]
    if len(top) < 2:
        raise RuntimeError("not enough sklearn-pipeline base models for stacking")

    def make():
        estimators = [(r["name"], r["make"]()) for r in top]
        return StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(alpha=1.0, random_state=42),
            n_jobs=-1, passthrough=False,
        )

    scores = cv_score(make, X, y, groups, "sklearn")
    return {"name": f"stacking({','.join(r['name'] for r in top)})",
            "best_params": {"final": "Ridge(alpha=1.0)"},
            "scores": scores, "make": make, "cat_pipeline": "sklearn"}


# ---- main ----------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=80)
    ap.add_argument("--ag-time", type=int, default=90,
                    help="AutoGluon time_limit per fold (seconds)")
    ap.add_argument("--skip-autogluon", action="store_true")
    args = ap.parse_args()

    X, y, groups = load_data()
    n_groups = len(np.unique(groups))
    print(f"Loaded {len(X)} rows, {n_groups} production-order groups, "
          f"target mean={y.mean():.2f}s std={y.std():.2f}s")
    print(f"CV: GroupKFold(5) by op_producao, Optuna trials={args.trials}")
    print()

    results = []
    tuners = [tune_ridge, tune_rf, tune_extratrees, tune_hgb, tune_gbr,
              tune_lightgbm, tune_xgboost, tune_catboost]
    for tuner in tuners:
        try:
            n = 15 if tuner is tune_ridge else args.trials
            r = tuner(X, y, groups, n_trials=n)
            results.append(r)
            s = r["scores"]
            print(f"  {r['name']:>30}  MAE={s['mae']:6.3f}  RMSE={s['rmse']:6.3f}  MAPE={s['mape']:6.2f}%")
        except Exception as e:
            print(f"  {tuner.__name__:>30}  FAILED: {e}")

    # stacking ensemble of top sklearn-pipeline base models
    try:
        r = evaluate_stacking(X, y, groups, results)
        results.append(r)
        s = r["scores"]
        print(f"  {r['name']:>30}  MAE={s['mae']:6.3f}  RMSE={s['rmse']:6.3f}  MAPE={s['mape']:6.2f}%")
    except Exception as e:
        print(f"  {'stacking':>30}  FAILED: {e}")

    # AutoGluon (its own internal HPO; no Optuna wrapper needed)
    if not args.skip_autogluon:
        try:
            r = evaluate_autogluon(X, y, groups, time_per_fold=args.ag_time)
            results.append(r)
            s = r["scores"]
            print(f"  {r['name']:>30}  MAE={s['mae']:6.3f}  RMSE={s['rmse']:6.3f}  MAPE={s['mape']:6.2f}%")
        except Exception as e:
            print(f"  {'autogluon':>30}  FAILED: {e}")

    results.sort(key=lambda r: r["scores"]["mae"])
    winner = results[0]
    print()
    print(f"Winner: {winner['name']}  (MAE={winner['scores']['mae']:.3f}s)")
    print(f"  best params: {winner['best_params']}")

    # refit winner on full dataset and persist
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if winner["cat_pipeline"] == "autogluon":
        from autogluon.tabular import TabularPredictor
        df_full = X.copy()
        df_full[TARGET] = y.values
        ag_path = OUT_DIR / "autogluon_best"
        if ag_path.exists():
            import shutil; shutil.rmtree(ag_path)
        predictor = TabularPredictor(
            label=TARGET, problem_type="regression",
            eval_metric="mean_absolute_error",
            path=str(ag_path), verbosity=0,
        )
        predictor.fit(train_data=df_full, presets="best_quality",
                      time_limit=args.ag_time * 2)
        print(f"\nSaved AutoGluon model -> {ag_path}")
    else:
        model = winner["make"]()
        X_fit = X.copy()
        if winner["cat_pipeline"] == "catboost":
            model.fit(X_fit, y, cat_features=CATEGORICAL)
        elif winner["cat_pipeline"] in ("lightgbm", "xgboost"):
            for c in CATEGORICAL:
                X_fit[c] = X_fit[c].astype("category")
            if winner["cat_pipeline"] == "lightgbm":
                model.fit(X_fit, y, categorical_feature=CATEGORICAL)
            else:
                model.fit(X_fit, y)
        else:
            model.fit(X_fit, y)
        import joblib
        joblib.dump(model, OUT_DIR / "best_model.joblib")
        print(f"\nSaved best model -> {OUT_DIR/'best_model.joblib'}")

    summary = {
        "winner": winner["name"],
        "winner_scores": winner["scores"],
        "winner_params": winner["best_params"],
        "leaderboard": [
            {"model": r["name"], "scores": r["scores"], "params": r["best_params"]}
            for r in results
        ],
        "dataset": {
            "rows": int(len(X)),
            "groups": int(n_groups),
            "target_mean": float(y.mean()),
            "target_std": float(y.std()),
            "categorical_features": CATEGORICAL,
            "numerical_features": NUMERICAL,
            "target": TARGET,
        },
        "cv": "GroupKFold(5) by op_producao",
    }
    (OUT_DIR / "leaderboard.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved leaderboard -> {OUT_DIR/'leaderboard.json'}")


if __name__ == "__main__":
    main()
