"""Build the CatBoost-ready training table.

`panel_task_features` holds only the task-level columns. The panel-level
attributes (dims, cladding, BOM aggregates) live in `panel_materials`, so
training joins them on `op_producao`.
"""
from __future__ import annotations

import json

import pandas as pd

from .config import Config
from .panels import build_tables
from .simulation import attach_durations


CATEGORICAL_FEATURES = [
    "panel_id", "panel_tipo", "categoria", "op_id",
    "cladding_material",
]
NUMERICAL_FEATURES = [
    "op_order", "largura_mm", "altura_mm", "espessura_mm", "area_m2",
    "bom_n_items", "bom_total_qtd", "num_operacoes",
]
TARGET = "target_duration_sec"


PANEL_ATTR_COLS = [
    "op_producao", "panel_id", "panel_tipo", "categoria",
    "largura_mm", "altura_mm", "espessura_mm", "area_m2",
    "cladding_material", "num_operacoes",
]


def _panel_attrs(materials: pd.DataFrame) -> pd.DataFrame:
    """One row per op_producao with panel-level attrs and BOM aggregates."""
    base = materials[PANEL_ATTR_COLS].drop_duplicates("op_producao")
    agg = (materials.groupby("op_producao")
           .agg(bom_n_items=("item_idx", "count"),
                bom_total_qtd=("qtd", "sum"))
           .reset_index())
    return base.merge(agg, on="op_producao", how="left")


def build_training_table(cfg: Config) -> pd.DataFrame:
    tasks, materials, ing = build_tables(cfg)
    panel_attrs = _panel_attrs(materials)
    feats = tasks.merge(panel_attrs, on="op_producao", how="left")

    real_durations = {
        (op_prod, o.op_id): o.duracao_seg
        for op_prod, b in ing.panels.items()
        for o in b.operations
    }
    df = attach_durations(cfg, feats, real_durations)

    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str)
    for c in NUMERICAL_FEATURES + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Keep op_producao as a sidecar column for group-aware CV / holdout.
    # Not used as a feature (it's a row identifier, not a signal).
    cols = ["op_producao"] + CATEGORICAL_FEATURES + NUMERICAL_FEATURES + [TARGET]
    return df[cols]


def write_training_table(cfg: Config) -> pd.DataFrame:
    df = build_training_table(cfg)
    cfg.training_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg.training_dir / "training_tasks.parquet", index=False)

    schema = {
        "training_tasks": {
            "granularity": "one row per (op_producao, op_id)",
            "categorical_features": CATEGORICAL_FEATURES,
            "numerical_features": NUMERICAL_FEATURES,
            "target": TARGET,
            "target_source": "real duracao_seg from OP_*.json (with size-aware noise)",
            "join": "panel_task_features ⋈ panel_materials on op_producao",
        }
    }
    (cfg.training_dir / "catboost_schema.json").write_text(
        json.dumps(schema, indent=2)
    )
    return df
