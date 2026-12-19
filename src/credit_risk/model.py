"""The final model: an EBM plus everything needed to score and explain one application."""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier

from .config import SEED
from .decision import outcome
from .features import prepare


def fit_ebm(X: pd.DataFrame, y, categorical: list[str], seed: int = SEED) -> ExplainableBoostingClassifier:
    types = ["nominal" if c in categorical else "continuous" for c in X.columns]
    model = ExplainableBoostingClassifier(
        feature_types=types,
        interactions=0,
        outer_bags=8,
        max_bins=256,
        min_samples_leaf=50,
        random_state=seed,
        n_jobs=-1,
    )
    return model.fit(X, y)


@dataclass
class CreditModel:
    ebm: ExplainableBoostingClassifier
    features: list[str]
    categorical: list[str]
    categories: dict[str, list[str]]
    defaults: dict[str, float]  # training medians, used for the demo's starting values
    cutoff: float
    low: float
    high: float
    metrics: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    modes: dict[str, str] = field(default_factory=dict)  # most common training categories, also for the demo
    version: str = "v1"
    dropped: dict[str, dict[str, float]] = field(default_factory=dict)  # v2: missing shares of dropped features

    def __setstate__(self, state: dict) -> None:
        # defaults for model files saved before these fields existed
        self.__dict__.update({"modes": {}, "version": "v1", "dropped": {}, **state})

    def frame(self, records: list[dict]) -> pd.DataFrame:
        """Records with any subset of features. Missing numbers stay empty; unknown categories become 'missing'."""
        rows = []
        for r in records:
            row = {}
            for c in self.features:
                v = r.get(c)
                if c in self.categorical:
                    row[c] = str(v) if v is not None and str(v) in self.categories[c] else "missing"
                else:
                    row[c] = float(v) if v is not None else np.nan
            rows.append(row)
        d = pd.DataFrame(rows, columns=self.features)
        for c in self.categorical:
            d[c] = pd.Categorical(d[c].where(d[c] != "missing"), categories=self.categories[c])
        return prepare(d, self.features, self.categorical)

    def predict(self, records: list[dict]) -> np.ndarray:
        return self.ebm.predict_proba(self.frame(records))[:, 1]

    def explain(self, records: list[dict], top: int = 5) -> list[list[dict]]:
        """Each feature's exact contribution on the log-odds scale. Positive = raises risk."""
        X = self.frame(records)
        terms = self.ebm.eval_terms(X)
        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(terms[i]))[:top]
            out.append(
                [{"feature": self.features[j], "value": X.iloc[i, j], "effect": float(terms[i, j])} for j in order]
            )
        return out

    def decide(self, records: list[dict]) -> list[str]:
        return list(outcome(self.predict(records), self.low, self.high))

    def save(self, path: str | Path) -> None:
        import interpret
        import sklearn

        self.versions = {
            "python": sys.version.split()[0],
            "interpret": interpret.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "CreditModel":
        return joblib.load(path)
