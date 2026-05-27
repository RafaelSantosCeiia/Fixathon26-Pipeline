"""Synthetic-time generation grounded in real JSON durations.

The JSON `OP_*.json` files give us a real `duracao_seg` per (op_producao,
op_id). We use those as the ground-truth target. For augmentation /
forecasting on unseen panels we expose a deterministic noise model:

    target = base * (1 + size_factor) * (1 + N(0, sigma))

where `base` is the real logged duration when available, falling back to
the per-(panel_tipo, op_id) mean across observed runs. Size factor only
fires for ops flagged as size-sensitive in config.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from .config import Config


def _row_seed(global_seed: int, op_producao: str, op_id: str) -> int:
    h = hashlib.sha256(f"{global_seed}|{op_producao}|{op_id}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def attach_durations(cfg: Config, features: pd.DataFrame,
                     real_durations: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Add `target_duration_sec` to the feature frame.

    `real_durations` maps (op_producao, op_id) -> seconds (from JSON).
    Missing entries fall back to the (panel_tipo, op_id) mean inferred from
    observed durations.
    """
    sim = cfg.simulation
    sigma = sim.noise_sigma
    size_sensitive = set(sim.size_sensitive_ops)

    df = features.copy()
    df["_real"] = df.apply(
        lambda r: real_durations.get((r["op_producao"], r["op_id"])), axis=1
    )
    type_mean = (df.dropna(subset=["_real"])
                 .groupby(["panel_tipo", "op_id"])["_real"].mean().to_dict())

    targets: list[float] = []
    for _, r in df.iterrows():
        base = r["_real"]
        if base is None or (isinstance(base, float) and math.isnan(base)):
            base = type_mean.get((r["panel_tipo"], r["op_id"]))
        if base is None:
            raise RuntimeError(
                f"No duration available for ({r['op_producao']}, {r['op_id']}) "
                f"and no type-level fallback."
            )

        size_factor = 0.0
        if r["op_id"] in size_sensitive and r["area_m2"]:
            size_factor = 0.15 * math.log1p(float(r["area_m2"]))

        rng = np.random.default_rng(_row_seed(sim.random_seed,
                                              r["op_producao"], r["op_id"]))
        noisy = float(base) * (1.0 + size_factor) * (1.0 + rng.normal(0.0, sigma))
        targets.append(round(max(0.5, noisy), 3))

    out = df.drop(columns=["_real"]).copy()
    out["target_duration_sec"] = targets
    return out
