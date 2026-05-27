"""Build the structural feature tables for inference and training.

Two outputs:
  - panel_task_features.parquet  -> one row per (op_producao, op_id)
  - panel_materials.parquet      -> long-format BOM (one row per material line)
"""
from __future__ import annotations

import pandas as pd

from .config import Config
from .ingest import Ingested, ingest


FEATURE_COLUMNS = [
    "op_producao", "op_id", "op_order", "op_descricao",
]

MATERIAL_COLUMNS = [
    "op_producao", "panel_id", "panel_tipo", "categoria",
    "largura_mm", "altura_mm", "espessura_mm", "area_m2",
    "cladding_material", "num_operacoes",
    "item_idx", "item", "material", "especificacao", "qtd", "un",
]


def _feature_rows(ing: Ingested) -> list[dict]:
    rows: list[dict] = []
    for op_prod, b in ing.panels.items():
        if not b.operations:
            continue
        op_dict = {e.op_id: e for e in ing.op_dicts.get(b.panel_tipo or "", [])}
        for op in b.operations:
            entry = op_dict.get(op.op_id)
            rows.append({
                "op_producao": op_prod,
                "op_id": op.op_id,
                "op_order": op.order,
                "op_descricao": entry.descricao if entry else "",
            })
    return rows


def _material_rows(ing: Ingested) -> list[dict]:
    rows: list[dict] = []
    for op_prod, b in ing.panels.items():
        area_m2 = None
        if b.largura_mm and b.altura_mm:
            area_m2 = round((b.largura_mm / 1000.0) * (b.altura_mm / 1000.0), 4)
        panel_attrs = {
            "op_producao": op_prod,
            "panel_id": b.panel_id,
            "panel_tipo": b.panel_tipo,
            "categoria": b.categoria,
            "largura_mm": b.largura_mm,
            "altura_mm": b.altura_mm,
            "espessura_mm": b.espessura_mm,
            "area_m2": area_m2,
            "cladding_material": b.cladding_material,
            "num_operacoes": len(b.operations),
        }
        for it in b.bom_items:
            rows.append({
                **panel_attrs,
                "item_idx": it.idx,
                "item": it.item,
                "material": it.material,
                "especificacao": it.especificacao,
                "qtd": it.qtd,
                "un": it.un,
            })
    return rows


def build_tables(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, Ingested]:
    ing = ingest(cfg.raw_dir)
    if not ing.panels:
        raise RuntimeError(f"No panels ingested from {cfg.raw_dir}.")
    feats = pd.DataFrame(_feature_rows(ing), columns=FEATURE_COLUMNS)
    mats = pd.DataFrame(_material_rows(ing), columns=MATERIAL_COLUMNS)
    return feats, mats, ing


def write_panel_task_features(cfg: Config) -> pd.DataFrame:
    feats, mats, _ = build_tables(cfg)
    cfg.features_dir.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(cfg.features_dir / "panel_task_features.parquet", index=False)
    mats.to_parquet(cfg.features_dir / "panel_materials.parquet", index=False)
    return feats
