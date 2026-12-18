"""Load the table made by notebook 1 (one row per application)."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import META, SPLITS


@dataclass
class Dataset:
    parts: dict[str, pd.DataFrame]  # train, early, valid, test
    features: list[str]  # model inputs, without META and audit_ columns
    categorical: list[str]

    def y(self, split: str):
        return self.parts[split]["target"].to_numpy()


def load_applications(path: str | Path) -> Dataset:
    df = pd.read_parquet(path).drop(columns=["previouscontdistrict_112M"], errors="ignore")
    features = [c for c in df.columns if c not in META and not c.startswith("audit_")]
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    train = df["split"] == "train"
    for c in categorical:  # categories are fixed from training weeks only
        levels = sorted(df.loc[train, c].dropna().unique())
        df[c] = pd.Categorical(df[c].where(df[c].isin(levels)), categories=levels)
    parts = {k: df[df["split"] == k] for k in SPLITS}
    return Dataset(parts, features, categorical)
