"""Build a CatBoost-ready inference frame for a given production order.

Joins `panel_task_features` (task-level) with `panel_materials` (panel-level
attributes), filters by key (op_producao or panel_id), and returns the
exact columns the model was trained on (no target).
"""
from __future__ import annotations

import pandas as pd

from .config import Config
from .training import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, _panel_attrs


FEATURE_ORDER = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def build_predict_input(cfg: Config, key: str) -> pd.DataFrame:
    """`key` matches either an op_producao (e.g. OP-2026-001) or a panel_id."""
    tasks_path = cfg.features_dir / "panel_task_features.parquet"
    mats_path = cfg.features_dir / "panel_materials.parquet"
    for p in (tasks_path, mats_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run `pipeline run-all` to generate it."
            )

    tasks = pd.read_parquet(tasks_path)
    materials = pd.read_parquet(mats_path)
    panel_attrs = _panel_attrs(materials)

    feats = tasks.merge(panel_attrs, on="op_producao", how="left")
    mask = (feats["op_producao"] == key) | (feats["panel_id"] == key)
    sel = feats[mask].copy()
    if sel.empty:
        raise ValueError(f"{key!r} not in panel_task_features / panel_materials")

    for c in CATEGORICAL_FEATURES:
        sel[c] = sel[c].astype(str)
    for c in NUMERICAL_FEATURES:
        sel[c] = pd.to_numeric(sel[c], errors="coerce")

    return sel[FEATURE_ORDER].reset_index(drop=True)
