"""Re-run the booster sweeps over N seeds to measure leaderboard stability.

Skips AutoGluon (slow) and Ridge (deterministic).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import warnings
from pathlib import Path

import numpy as np
import optuna

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark as B  # reuse tuners from the main benchmark script

OUT = ROOT / "data/training/benchmark/stability.json"

TUNERS = [
    ("random_forest", B.tune_rf),
    ("extra_trees", B.tune_extratrees),
    ("hist_gradient_boosting", B.tune_hgb),
    ("gradient_boosting", B.tune_gbr),
    ("lightgbm", B.tune_lightgbm),
    ("xgboost", B.tune_xgboost),
    ("catboost", B.tune_catboost),
]


def run_seed(seed: int, trials: int) -> dict[str, dict[str, float]]:
    # patch the global TPESampler seed and model random_state via monkey-style
    # rewriting won't work cleanly — instead we monkey-patch optuna sampler
    # default and the random_state used inside each tuner factory by wrapping.
    original = optuna.samplers.TPESampler

    def seeded(*a, **kw):
        kw.setdefault("seed", seed)
        kw["seed"] = seed
        return original(*a, **kw)

    optuna.samplers.TPESampler = seeded
    try:
        X, y, groups = B.load_data()
        out = {}
        for name, tuner in TUNERS:
            r = tuner(X, y, groups, n_trials=trials)
            out[name] = r["scores"]
            print(f"  seed={seed} {name:>25} MAE={r['scores']['mae']:.3f}")
        return out
    finally:
        optuna.samplers.TPESampler = original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1234])
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()

    print(f"Stability sweep: seeds={args.seeds} trials={args.trials} per model")
    print()
    per_seed = {}
    for s in args.seeds:
        print(f"--- seed {s} ---")
        per_seed[s] = run_seed(s, args.trials)

    summary = {}
    for name, _ in TUNERS:
        maes = [per_seed[s][name]["mae"] for s in args.seeds]
        rmses = [per_seed[s][name]["rmse"] for s in args.seeds]
        mapes = [per_seed[s][name]["mape"] for s in args.seeds]
        summary[name] = {
            "mae_mean": float(statistics.mean(maes)),
            "mae_std": float(statistics.stdev(maes)) if len(maes) > 1 else 0.0,
            "rmse_mean": float(statistics.mean(rmses)),
            "rmse_std": float(statistics.stdev(rmses)) if len(rmses) > 1 else 0.0,
            "mape_mean": float(statistics.mean(mapes)),
            "mape_std": float(statistics.stdev(mapes)) if len(mapes) > 1 else 0.0,
            "per_seed_mae": dict(zip(args.seeds, maes)),
        }

    ranked = sorted(summary.items(), key=lambda kv: kv[1]["mae_mean"])
    print("\n=== Stability summary (sorted by mean MAE) ===")
    for name, s in ranked:
        print(f"  {name:>25}  MAE mean={s['mae_mean']:.3f} ± {s['mae_std']:.3f}  "
              f"RMSE={s['rmse_mean']:.3f} ± {s['rmse_std']:.3f}  "
              f"MAPE={s['mape_mean']:.2f}% ± {s['mape_std']:.2f}%")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "config": {"seeds": args.seeds, "trials_per_model": args.trials},
        "per_seed": per_seed,
        "summary": summary,
    }, indent=2))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
