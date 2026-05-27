"""Config loader and shared dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class BOMItem:
    idx: int
    item: str
    material: str
    especificacao: str
    qtd: float
    un: str


@dataclass
class OpDictEntry:
    op_id: str
    descricao: str
    order: int


@dataclass
class PanelOperation:
    """One operation as logged in the OP_*.json file."""
    op_id: str
    duracao_seg: float
    timestamp_inicio: float
    timestamp_fim: float
    order: int


@dataclass
class PanelBundle:
    panel_id: str
    panel_tipo: str | None = None
    categoria: str | None = None
    op_producao: str | None = None
    largura_mm: int | None = None
    altura_mm: int | None = None
    espessura_mm: int | None = None
    cladding_material: str | None = None
    total_seg: float | None = None
    bom_items: list[BOMItem] = field(default_factory=list)
    operations: list[PanelOperation] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)


@dataclass
class SimulationCfg:
    random_seed: int
    noise_sigma: float
    size_sensitive_ops: list[str]


@dataclass
class Config:
    raw_dir: Path
    features_dir: Path
    training_dir: Path
    simulation: SimulationCfg

    @classmethod
    def load(cls, path: str = "config/panels.yaml") -> "Config":
        raw = yaml.safe_load(Path(path).read_text())
        paths = raw["paths"]
        return cls(
            raw_dir=Path(paths["raw_dir"]),
            features_dir=Path(paths["features_dir"]),
            training_dir=Path(paths["training_dir"]),
            simulation=SimulationCfg(**raw["simulation"]),
        )
