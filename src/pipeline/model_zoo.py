"""Registry mapping benchmark model_name -> sklearn Pipeline builder.

Used by `model.train_model` so any benchmark winner can be turned into a
deploy artifact without code changes. AutoGluon and stacking ensembles are
intentionally excluded — they require fundamentally different persistence
paths (AutoGluon writes its own predictor directory; stacking needs
sub-model instantiation). When the benchmark winner falls outside this
registry, `train_model` falls back to the next-best supported model.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .training import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def _ordinal_pre():
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORICAL_FEATURES),
        ("num", "passthrough", NUMERICAL_FEATURES),
    ])


def _onehot_pre():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("num", "passthrough", NUMERICAL_FEATURES),
    ])


def _build_extra_trees(params):
    return Pipeline([("pre", _ordinal_pre()),
                     ("et", ExtraTreesRegressor(random_state=42, n_jobs=-1, **params))])


def _build_random_forest(params):
    return Pipeline([("pre", _ordinal_pre()),
                     ("rf", RandomForestRegressor(random_state=42, n_jobs=-1, **params))])


def _build_gradient_boosting(params):
    return Pipeline([("pre", _ordinal_pre()),
                     ("gbr", GradientBoostingRegressor(random_state=42, **params))])


def _build_hist_gradient_boosting(params):
    return Pipeline([("pre", _ordinal_pre()),
                     ("hgb", HistGradientBoostingRegressor(random_state=42, **params))])


def _build_ridge(params):
    return Pipeline([("pre", _onehot_pre()),
                     ("ridge", Ridge(random_state=42, **params))])


BUILDERS = {
    "extra_trees": _build_extra_trees,
    "random_forest": _build_random_forest,
    "gradient_boosting": _build_gradient_boosting,
    "hist_gradient_boosting": _build_hist_gradient_boosting,
    "ridge": _build_ridge,
}


def supported(name: str) -> bool:
    return name in BUILDERS


def build(name: str, params: dict) -> Pipeline:
    if name not in BUILDERS:
        raise NotImplementedError(
            f"Model '{name}' is not in the deploy zoo. Add a builder in "
            f"src/pipeline/model_zoo.py to enable autonomous promotion."
        )
    return BUILDERS[name](params)
