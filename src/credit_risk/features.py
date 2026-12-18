"""Feature ranking and the input format the EBM expects."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import SEED, SENSITIVE
from .data import Dataset


def prepare(d: pd.DataFrame, cols: list[str], categorical: list[str]) -> pd.DataFrame:
    """Numbers as float, categories as text with 'missing' for empty values."""
    X = d[[c for c in cols if c not in categorical]].astype("float64")
    for c in cols:
        if c in categorical:
            X[c] = d[c].astype(object).where(d[c].notna(), "missing").astype(str)
    return X[cols]


def fit_lightgbm(ds: Dataset, cols: list[str], seed: int = SEED) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        ds.parts["train"][cols],
        ds.y("train"),
        eval_set=[(ds.parts["early"][cols], ds.y("early"))],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def is_sensitive(col: str) -> bool:
    return any(s in col.lower() for s in SENSITIVE)


def rank_features(ds: Dataset) -> list[str]:
    """Rank by mean absolute SHAP value on the early-stopping weeks, so memorised features don't look good."""
    model = fit_lightgbm(ds, ds.features)
    contrib = np.asarray(model.predict_proba(ds.parts["early"][ds.features], pred_contrib=True))[:, :-1]
    ranked = pd.Series(np.abs(contrib).mean(axis=0), index=ds.features).sort_values(ascending=False)
    return [c for c in ranked.index if not is_sensitive(c)]
