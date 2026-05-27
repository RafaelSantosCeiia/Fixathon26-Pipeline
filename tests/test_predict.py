"""End-to-end golden-path test for the inference pipeline.

Assumes `pipeline run-all` and `pipeline train` have produced the standard
artifacts under data/. The test exercises load → predict → schema validation
without retraining (keeps the run fast and deterministic).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import Config  # noqa: E402
from pipeline.model import (  # noqa: E402
    ModelArtifacts,
    load_model,
    predict_for_key,
)
from pipeline.training import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET,
)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config.load(str(ROOT / "config" / "panels.yaml"))


@pytest.fixture(scope="module")
def artifacts(cfg) -> ModelArtifacts:
    arts = ModelArtifacts.under(cfg.training_dir)
    for p in (arts.joblib_path, arts.skops_path, arts.meta_path):
        if not p.exists():
            pytest.skip(f"missing artifact {p} — run `pipeline train` first")
    return arts


def test_meta_schema_matches_training_module(artifacts):
    meta = json.loads(artifacts.meta_path.read_text())
    assert meta["feature_schema"]["categorical"] == CATEGORICAL_FEATURES
    assert meta["feature_schema"]["numerical"] == NUMERICAL_FEATURES
    assert meta["feature_schema"]["target"] == TARGET
    assert meta["training_rows"] > 0
    assert "library_versions" in meta and meta["library_versions"]


def test_load_skops_and_joblib_agree(cfg, artifacts):
    m_skops, meta_s = load_model(cfg, prefer="skops")
    m_joblib, meta_j = load_model(cfg, prefer="joblib")
    assert meta_s == meta_j
    train_df = pd.read_parquet(cfg.training_dir / "training_tasks.parquet")
    X = train_df[CATEGORICAL_FEATURES + NUMERICAL_FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(str)
    for c in NUMERICAL_FEATURES:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    np.testing.assert_allclose(m_skops.predict(X), m_joblib.predict(X), atol=1e-9)


def test_predict_for_known_op_producao(cfg):
    feats = pd.read_parquet(cfg.features_dir / "panel_task_features.parquet")
    key = feats["op_producao"].iloc[0]
    n_ops = (feats["op_producao"] == key).sum()
    preds, warns = predict_for_key(cfg, key)
    assert warns == [], f"unexpected warnings for a known key: {warns}"
    # one row per op + a trailing TOTAL row
    assert len(preds) == n_ops + 1
    assert preds.iloc[-1]["op_id"] == "TOTAL"
    per_op = preds[preds["op_id"] != "TOTAL"]["predicted_duration_sec"].astype(float)
    assert per_op.notna().all()
    assert (per_op > 0).all() and (per_op < 600).all(), \
        f"predictions out of sane 0–600s range: {per_op.tolist()}"


def _ground_truth_totals(cfg) -> dict[str, float]:
    """Map op_producao -> total_seg from every raw OP_*.json."""
    import glob
    out: dict[str, float] = {}
    for jp in glob.glob(str(cfg.raw_dir / "**/*.json"), recursive=True):
        try:
            d = json.loads(Path(jp).read_text())
        except Exception:
            continue
        op = d.get("ordem_producao")
        if op and "total_seg" in d:
            out[op] = float(d["total_seg"])
    return out


def test_predict_total_within_envelope_of_real(cfg):
    """Predicted totals should track real totals across the whole dataset.
    Asserts the *distribution* of relative errors, not a single sample."""
    truth = _ground_truth_totals(cfg)
    if not truth:
        pytest.skip("no JSON ground truth found")

    errors: list[tuple[str, float, float, float]] = []
    for key, real_total in truth.items():
        try:
            preds, _ = predict_for_key(cfg, key)
        except ValueError:
            continue
        pred_total = float(preds.iloc[-1]["predicted_duration_sec"])
        if real_total <= 0:
            continue
        rel_err = abs(pred_total - real_total) / real_total
        errors.append((key, real_total, pred_total, rel_err))

    assert len(errors) >= 5, f"too few evaluable keys ({len(errors)})"
    rels = np.array([e[3] for e in errors])
    median = float(np.median(rels))
    p95 = float(np.percentile(rels, 95))
    worst = max(errors, key=lambda e: e[3])
    assert median < 0.15, (
        f"median relative error {median*100:.1f}% > 15% across "
        f"{len(errors)} ops. Worst: {worst[0]} pred={worst[2]:.1f}s "
        f"real={worst[1]:.1f}s ({worst[3]*100:.1f}%)"
    )
    assert p95 < 0.40, (
        f"p95 relative error {p95*100:.1f}% > 40% across {len(errors)} ops. "
        f"Worst: {worst[0]} pred={worst[2]:.1f}s real={worst[1]:.1f}s "
        f"({worst[3]*100:.1f}%)"
    )


def test_unknown_key_raises(cfg):
    with pytest.raises(ValueError):
        predict_for_key(cfg, "OP-9999-999")
