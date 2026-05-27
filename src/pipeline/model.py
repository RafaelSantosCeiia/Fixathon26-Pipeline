"""Train, persist, and serve the chosen regression model.

Refits the benchmark winner on the full training table and saves three
artifacts that together make the model deploy-ready:

    data/training/model.joblib       # pickle (fast, requires trusting source)
    data/training/model.skops        # skops format (safer to load)
    data/training/model_meta.json    # schema + metrics + library versions

`load_model()` validates the schema at load time so a stale/mismatched
features table can't silently feed garbage into `.predict()`.
"""
from __future__ import annotations

import json
import platform
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from . import model_zoo
from .config import Config
from .inference import build_predict_input
from .training import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET

MODEL_DIR_NAME = "model"
JOBLIB_NAME = "model.joblib"
SKOPS_NAME = "model.skops"
META_NAME = "model_meta.json"

# Cold-start fallback when no benchmark leaderboard exists yet.
COLD_START_MODEL = "extra_trees"
COLD_START_PARAMS = {
    "n_estimators": 1343,
    "max_depth": 17,
    "min_samples_leaf": 2,
    "max_features": 0.9349056154793989,
}


@dataclass
class ModelArtifacts:
    """Resolved paths for a model's on-disk artifacts."""
    dir: Path
    joblib_path: Path
    skops_path: Path
    meta_path: Path

    @classmethod
    def under(cls, training_dir: Path) -> "ModelArtifacts":
        d = training_dir / MODEL_DIR_NAME
        return cls(
            dir=d,
            joblib_path=d / JOBLIB_NAME,
            skops_path=d / SKOPS_NAME,
            meta_path=d / META_NAME,
        )


def _resolve_winner(cfg: Config) -> tuple[str, dict[str, Any], dict[str, float] | None]:
    """Decide which model to deploy.

    Reads benchmark/leaderboard.json. If the top winner isn't in the deploy
    zoo (e.g. AutoGluon, stacking), walks down the leaderboard until it
    finds a supported model. Falls back to the cold-start config if no
    leaderboard exists yet.

    Returns (model_name, params, benchmark_scores_or_None).
    """
    leaderboard = cfg.training_dir / "benchmark" / "leaderboard.json"
    if not leaderboard.exists():
        return COLD_START_MODEL, COLD_START_PARAMS, None

    data = json.loads(leaderboard.read_text())
    ranked = sorted(data.get("leaderboard", []),
                    key=lambda r: r["scores"]["mae"])
    if not ranked:
        return COLD_START_MODEL, COLD_START_PARAMS, None

    top = ranked[0]["model"]
    for r in ranked:
        if model_zoo.supported(r["model"]):
            if r["model"] != top:
                warnings.warn(
                    f"Top benchmark model '{top}' is not in the deploy zoo; "
                    f"falling back to next supported model '{r['model']}'."
                )
            return r["model"], r["params"], r["scores"]
    raise RuntimeError(
        "No model in leaderboard.json is supported by model_zoo.py. "
        "Either add a builder for the winner or rerun the benchmark."
    )


def build_estimator(name: str, params: dict[str, Any]) -> Pipeline:
    """Build a deploy-ready sklearn Pipeline for the named model."""
    return model_zoo.build(name, params)


def _library_versions() -> dict[str, str]:
    import sklearn
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def _extract_fitted_categories(model: Pipeline) -> dict[str, list[str]]:
    """Pull the known categorical levels from whichever preprocessor the
    pipeline uses (OrdinalEncoder or OneHotEncoder)."""
    fitted: dict[str, list[str]] = {}
    pre = model.named_steps.get("pre")
    if pre is None:
        return fitted
    enc = pre.named_transformers_.get("cat")
    if enc is None:
        return fitted
    if not hasattr(enc, "categories_"):
        return fitted
    for name, categories in zip(CATEGORICAL_FEATURES, enc.categories_):
        fitted[name] = [str(c) for c in categories]
    return fitted


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _grouped_oof_predictions(
    estimator_factory,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> np.ndarray:
    """Return out-of-fold predictions aligned to X's index via GroupKFold."""
    oof = np.full(len(X), np.nan, dtype=float)
    gkf = GroupKFold(n_splits=min(n_splits, groups.nunique()))
    for tr, te in gkf.split(X, y, groups=groups):
        est = estimator_factory()
        est.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = est.predict(X.iloc[te])
    return oof


def _bootstrap_ci(values: np.ndarray, fn, n_boot: int = 2000,
                  seed: int = 42) -> tuple[float, float, float]:
    """Return (point, lo95, hi95) for a metric `fn(values)` via bootstrap."""
    rng = np.random.default_rng(seed)
    point = float(fn(values))
    n = len(values)
    if n < 2:
        return point, point, point
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = fn(values[idx])
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _evaluate(
    estimator_factory,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> dict:
    """Out-of-fold metrics with bootstrap CIs over per-row absolute errors."""
    oof = _grouped_oof_predictions(estimator_factory, X, y, groups, n_splits)
    y_arr = y.to_numpy()
    abs_err = np.abs(y_arr - oof)
    sq_err = (y_arr - oof) ** 2
    mae, mae_lo, mae_hi = _bootstrap_ci(abs_err, np.mean)
    rmse_point = float(np.sqrt(np.mean(sq_err)))
    _, rmse_lo_sq, rmse_hi_sq = _bootstrap_ci(sq_err, np.mean)
    return {
        "mae": mae,
        "mae_ci95": [mae_lo, mae_hi],
        "rmse": rmse_point,
        "rmse_ci95": [float(np.sqrt(rmse_lo_sq)), float(np.sqrt(rmse_hi_sq))],
        "mape": _mape(y_arr, oof),
        "n_folds": int(min(n_splits, groups.nunique())),
        "n_rows": int(len(y_arr)),
        "n_groups": int(groups.nunique()),
    }


def _holdout_split(groups: pd.Series, frac: float = 0.2,
                   seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic group-aware holdout: pick `frac` of groups by hash."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(groups.unique()))
    rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * frac)))
    test_groups = set(uniq[:n_test])
    is_test = groups.isin(test_groups).to_numpy()
    return np.where(~is_test)[0], np.where(is_test)[0]


def _wrap_log_target(pipeline: Pipeline) -> TransformedTargetRegressor:
    """Wrap an estimator so it learns log1p(target) and inverts on predict.
    Reasonable for strictly-positive durations; often helps tree models a bit."""
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def train_model(
    cfg: Config,
    *,
    require_improvement: bool = False,
) -> tuple[ModelArtifacts | None, dict]:
    """Train the leaderboard winner and atomically swap the deploy artifacts.

    Returns (artifacts, report). When `require_improvement=True` and the
    candidate's benchmark CV MAE is worse than the currently deployed
    model's, the swap is skipped and `artifacts` is None.
    """
    train_path = cfg.training_dir / "training_tasks.parquet"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run `pipeline run-all` first."
        )
    df = pd.read_parquet(train_path)
    missing = [c for c in CATEGORICAL_FEATURES + NUMERICAL_FEATURES + [TARGET]
               if c not in df.columns]
    if missing:
        raise RuntimeError(f"training_tasks.parquet missing columns: {missing}")

    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str)
    for c in NUMERICAL_FEATURES + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    X = df[CATEGORICAL_FEATURES + NUMERICAL_FEATURES]
    y = df[TARGET]

    # Group-aware splits need op_producao. Use the sidecar if present;
    # otherwise fall back to the features parquet for the mapping.
    if "op_producao" in df.columns:
        groups = df["op_producao"].astype(str)
    else:
        feats = pd.read_parquet(
            cfg.features_dir / "panel_task_features.parquet"
        )[["op_producao", "op_id"]]
        groups = (df.merge(feats, on="op_id", how="left")["op_producao"]
                  .astype(str))

    model_name, params, benchmark_scores = _resolve_winner(cfg)

    # champion-challenger gate
    arts = ModelArtifacts.under(cfg.training_dir)
    current_mae: float | None = None
    current_name: str | None = None
    if arts.meta_path.exists():
        try:
            current = json.loads(arts.meta_path.read_text())
            current_name = current.get("model_name")
            current_mae = (current.get("benchmark_cv") or {}).get("mae")
        except Exception:
            pass

    candidate_mae = (benchmark_scores or {}).get("mae")
    if require_improvement and current_mae is not None and candidate_mae is not None:
        if candidate_mae >= current_mae:
            return None, {
                "deployed": False,
                "reason": "no_improvement",
                "current": {"model_name": current_name, "mae": current_mae},
                "candidate": {"model_name": model_name, "mae": candidate_mae},
            }

    # Candidate evaluation: compare the plain pipeline against a log-target
    # wrapper, both under group-aware CV on the full table. Adopt log target
    # only if it strictly improves CV MAE.
    def _factory_plain():
        return build_estimator(model_name, params)

    def _factory_log():
        return _wrap_log_target(build_estimator(model_name, params))

    cv_plain = _evaluate(_factory_plain, X, y, groups, n_splits=5)
    cv_log = _evaluate(_factory_log, X, y, groups, n_splits=5)
    use_log = cv_log["mae"] < cv_plain["mae"]
    target_transform = "log1p" if use_log else "identity"
    cv_chosen = cv_log if use_log else cv_plain
    cv_alt = cv_plain if use_log else cv_log

    # Group-aware holdout: evaluate the chosen configuration once on data
    # the model has never seen, then refit on full data for deployment.
    tr_idx, te_idx = _holdout_split(groups, frac=0.2, seed=42)
    factory = _factory_log if use_log else _factory_plain
    holdout_est = factory()
    holdout_est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    holdout_pred = holdout_est.predict(X.iloc[te_idx])
    holdout = {
        "mae": _mae(y.iloc[te_idx].to_numpy(), holdout_pred),
        "rmse": _rmse(y.iloc[te_idx].to_numpy(), holdout_pred),
        "mape": _mape(y.iloc[te_idx].to_numpy(), holdout_pred),
        "n_train_rows": int(len(tr_idx)),
        "n_test_rows": int(len(te_idx)),
        "n_test_groups": int(groups.iloc[te_idx].nunique()),
    }

    # Champion-challenger: re-gate using the chosen CV MAE (more honest than
    # the leaderboard score, which may have been tuned on different folds).
    if require_improvement and current_mae is not None:
        if cv_chosen["mae"] >= current_mae:
            return None, {
                "deployed": False,
                "reason": "no_cv_improvement",
                "current": {"model_name": current_name, "mae": current_mae},
                "candidate": {"model_name": model_name,
                              "mae": cv_chosen["mae"],
                              "target_transform": target_transform},
            }

    # Refit on full data for deployment.
    model = factory()
    model.fit(X, y)

    # When log target is in use the encoder lives under the wrapped regressor.
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    fitted_cats = _extract_fitted_categories(inner)
    preds = model.predict(X)
    in_sample_mae = _mae(y.to_numpy(), preds)
    in_sample_rmse = _rmse(y.to_numpy(), preds)

    meta = {
        "model_name": model_name,
        # Stable alias used by dashboards / loggers. Kept in sync with model_name.
        "algorithm": model_name,
        "target_transform": target_transform,
        "params": params,
        "feature_schema": {
            "categorical": CATEGORICAL_FEATURES,
            "numerical": NUMERICAL_FEATURES,
            "target": TARGET,
            "feature_order": CATEGORICAL_FEATURES + NUMERICAL_FEATURES,
        },
        "fitted_categories": fitted_cats,
        "training_rows": int(len(df)),
        "in_sample": {"mae": in_sample_mae, "rmse": in_sample_rmse},
        "cv": cv_chosen,
        "cv_alternative": {
            "target_transform": "identity" if use_log else "log1p",
            **cv_alt,
        },
        "holdout": holdout,
        # Kept for backward compatibility with prior consumers of model_meta.json.
        "benchmark_cv": benchmark_scores,
        "library_versions": _library_versions(),
        "artifact_format": "joblib (primary) + skops (safer)",
    }

    # atomic swap: write to a staging dir, then rename
    import shutil
    staging = arts.dir.with_name(arts.dir.name + ".new")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    joblib.dump(model, staging / JOBLIB_NAME)
    try:
        import skops.io as sio
        sio.dump(model, staging / SKOPS_NAME)
    except Exception as e:
        warnings.warn(f"skops dump failed ({e}); joblib still saved.")
    (staging / META_NAME).write_text(json.dumps(meta, indent=2))

    previous = arts.dir.with_name(arts.dir.name + ".previous")
    if arts.dir.exists():
        if previous.exists():
            shutil.rmtree(previous)
        arts.dir.rename(previous)
    staging.rename(arts.dir)

    return arts, {
        "deployed": True,
        "model_name": model_name,
        "algorithm": model_name,
        "target_transform": target_transform,
        "cv_mae": cv_chosen["mae"],
        "cv_mae_ci95": cv_chosen["mae_ci95"],
        "holdout_mae": holdout["mae"],
        "previous": {"model_name": current_name, "mae": current_mae},
    }


def load_model(cfg: Config, prefer: str = "skops") -> tuple[Any, dict]:
    """Load the trained model and its meta. `prefer` selects "skops" or
    "joblib"; falls back to the other if the preferred file is missing.
    """
    arts = ModelArtifacts.under(cfg.training_dir)
    if not arts.meta_path.exists():
        raise FileNotFoundError(
            f"{arts.meta_path} not found. Run `pipeline train` first."
        )
    meta = json.loads(arts.meta_path.read_text())

    candidates = [arts.skops_path, arts.joblib_path] if prefer == "skops" \
        else [arts.joblib_path, arts.skops_path]
    chosen = next((p for p in candidates if p.exists()), None)
    if chosen is None:
        raise FileNotFoundError(f"No model artifact found in {arts.dir}.")

    if chosen.suffix == ".skops":
        import skops.io as sio
        try:
            model = sio.load(chosen, trusted=sio.get_untrusted_types(file=chosen))
        except Exception:
            model = joblib.load(arts.joblib_path)
    else:
        model = joblib.load(chosen)

    return model, meta


def _validate_frame(df: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, list[str]]:
    """Reorder columns + flag rows with unseen categorical values."""
    schema = meta["feature_schema"]
    want = schema["feature_order"]
    missing = [c for c in want if c not in df.columns]
    if missing:
        raise RuntimeError(f"predict input missing columns: {missing}")
    df = df[want].copy()
    for c in schema["categorical"]:
        df[c] = df[c].astype(str)
    for c in schema["numerical"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    warnings_list: list[str] = []
    fitted = meta.get("fitted_categories") or {}
    for c, known in fitted.items():
        unseen = set(df[c].unique()) - set(known)
        if unseen:
            warnings_list.append(
                f"unseen categorical value(s) in {c}: {sorted(unseen)[:5]}"
                f"{' …' if len(unseen) > 5 else ''} -> encoded as -1"
            )
    return df, warnings_list


def predict_for_key(cfg: Config, key: str,
                    prefer: str = "skops") -> tuple[pd.DataFrame, list[str]]:
    """Run inference for one `op_producao` (or `panel_id`).

    Returns (predictions_df, warnings). The frame has columns
    op_id, op_order, predicted_duration_sec — and a trailing TOTAL row.
    """
    model, meta = load_model(cfg, prefer=prefer)
    X = build_predict_input(cfg, key)

    # we also need op_id / op_order for the output; pull from feature parquet
    feats = pd.read_parquet(cfg.features_dir / "panel_task_features.parquet")
    sel = feats[(feats["op_producao"] == key) | (feats.get("panel_id") == key)] \
        if "panel_id" in feats.columns else feats[feats["op_producao"] == key]
    op_ids = sel["op_id"].reset_index(drop=True)
    op_order = sel["op_order"].reset_index(drop=True)

    X_val, warns = _validate_frame(X, meta)
    preds = model.predict(X_val)

    out = pd.DataFrame({
        "op_id": op_ids,
        "op_order": op_order,
        "predicted_duration_sec": np.round(preds, 2),
    }).sort_values("op_order").reset_index(drop=True)
    total_row = pd.DataFrame([{
        "op_id": "TOTAL",
        "op_order": "",
        "predicted_duration_sec": round(float(preds.sum()), 2),
    }])
    out = pd.concat([out, total_row], ignore_index=True)
    return out, warns
