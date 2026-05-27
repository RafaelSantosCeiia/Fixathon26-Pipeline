"""Run interpretability analyses on the trained winner model.

Generates under data/training/analysis/:
  - permutation_importance.csv + .png
  - shap_summary.png + shap_values_sample.csv
  - pdp_<feature>.png and ice_<feature>.png for the top numerical features

PDP/ICE works on the sklearn Pipeline directly. SHAP uses TreeExplainer on
the raw GradientBoostingRegressor with manually preprocessed inputs (the
Pipeline wraps the preprocessor so we transform once and pass dense floats).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import (
    PartialDependenceDisplay,
    permutation_importance,
)
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import Config  # noqa: E402
from pipeline.model import load_model  # noqa: E402
from pipeline.training import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET,
)

OUT = ROOT / "data/training/analysis"
TOP_N_FOR_PDP = 5


def main():
    cfg = Config.load(str(ROOT / "config" / "panels.yaml"))
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg.training_dir / "training_tasks.parquet")
    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    X = df[feature_cols].copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(str)
    for c in NUMERICAL_FEATURES:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    y = df[TARGET].astype(float)

    feats = pd.read_parquet(cfg.features_dir / "panel_task_features.parquet")
    groups = feats["op_producao"].values

    model, meta = load_model(cfg, prefer="joblib")
    print(f"Loaded model: {meta['model_name']}  rows={len(X)}  features={len(feature_cols)}")

    # ---- Permutation importance (group-aware via held-out fold) ------------
    print("\n[1/3] permutation importance ...")
    gkf = GroupKFold(n_splits=5)
    tr_idx, te_idx = next(iter(gkf.split(X, y, groups)))
    Xte, yte = X.iloc[te_idx], y.iloc[te_idx]
    perm = permutation_importance(
        model, Xte, yte,
        n_repeats=20, random_state=42, n_jobs=-1,
        scoring="neg_mean_absolute_error",
    )
    perm_df = (pd.DataFrame({
        "feature": feature_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True))
    perm_df.to_csv(OUT / "permutation_importance.csv", index=False)
    print(perm_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    order = perm_df.iloc[::-1]
    ax.barh(order["feature"], order["importance_mean"],
            xerr=order["importance_std"], color="steelblue")
    ax.set_xlabel("Permutation importance (Δ MAE)")
    ax.set_title("Permutation feature importance (held-out fold)")
    fig.tight_layout()
    fig.savefig(OUT / "permutation_importance.png", dpi=140)
    plt.close(fig)

    # ---- SHAP (TreeExplainer on the inner GBR) -----------------------------
    print("\n[2/3] SHAP TreeExplainer ...")
    pre = model.named_steps["pre"]
    gbr = model.named_steps["gbr"]
    X_trans = pd.DataFrame(pre.transform(X), columns=feature_cols)
    explainer = shap.TreeExplainer(gbr)
    shap_vals = explainer.shap_values(X_trans)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    shap_imp = (pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    shap_imp.to_csv(OUT / "shap_importance.csv", index=False)
    print(shap_imp.to_string(index=False))

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X_trans, feature_names=feature_cols,
                      show=False, plot_type="dot")
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary.png", dpi=140)
    plt.close()

    # sample SHAP values for downstream inspection
    sample_idx = np.random.RandomState(0).choice(len(X_trans), size=min(50, len(X_trans)), replace=False)
    sample = X_trans.iloc[sample_idx].copy()
    sample["__shap_sum__"] = shap_vals[sample_idx].sum(axis=1)
    sample.to_csv(OUT / "shap_values_sample.csv", index=False)

    # ---- PDP / ICE on top-N features by permutation importance ----------
    print("\n[3/3] PDP / ICE ...")
    top_features = perm_df["feature"].head(TOP_N_FOR_PDP).tolist()
    for feat in top_features:
        # PDP/ICE for categoricals doesn't work well via sklearn’s display,
        # so we restrict to numerical features.
        if feat not in NUMERICAL_FEATURES:
            print(f"  skip {feat} (categorical)")
            continue
        try:
            fig, ax = plt.subplots(figsize=(7, 5))
            PartialDependenceDisplay.from_estimator(
                model, X, [feat], kind="both", ax=ax,
                ice_lines_kw={"alpha": 0.15, "color": "tab:blue"},
                pd_line_kw={"color": "crimson", "linewidth": 2.5},
            )
            ax.set_title(f"PDP + ICE — {feat}")
            fig.tight_layout()
            fig.savefig(OUT / f"pdp_ice_{feat}.png", dpi=140)
            plt.close(fig)
            print(f"  saved pdp_ice_{feat}.png")
        except Exception as e:
            print(f"  skip {feat}: {e}")

    summary = {
        "model": meta["model_name"],
        "rows": int(len(X)),
        "permutation_top5": perm_df.head(5).to_dict("records"),
        "shap_top5": shap_imp.head(5).to_dict("records"),
        "pdp_features": top_features,
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved analysis outputs -> {OUT}")


if __name__ == "__main__":
    main()
