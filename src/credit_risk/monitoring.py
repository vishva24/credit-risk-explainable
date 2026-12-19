"""Drift checks that need no outcomes (PSI, missing values) and a calibration check that does."""

import numpy as np
import pandas as pd


def make_binner(reference: pd.Series):
    """Bins fixed on the reference period: deciles for numbers, top 10 levels for categories, plus 'missing'."""
    if not pd.api.types.is_numeric_dtype(reference):
        top = list(reference.value_counts().index[:10])
        index = {v: i + 2 for i, v in enumerate(top)}

        def ids(s: pd.Series):
            return np.where(s.isna(), 0, s.astype(object).map(index).fillna(1)).astype(int)

        return ids, len(top) + 2
    edges = np.unique(np.nanquantile(reference.to_numpy(float), np.linspace(0.1, 0.9, 9)))

    def ids(s: pd.Series):
        v = s.to_numpy(float)
        return np.where(np.isnan(v), 0, np.searchsorted(edges, v, side="right") + 1).astype(int)

    return ids, len(edges) + 2


def psi(reference_ids, current_ids, n_bins: int) -> float:
    """Population stability index. < 0.1 stable, 0.1-0.25 watch, > 0.25 large shift."""
    a = np.clip(np.bincount(reference_ids, minlength=n_bins) / len(reference_ids), 1e-4, None)
    b = np.clip(np.bincount(current_ids, minlength=n_bins) / len(current_ids), 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def availability_report(reference: pd.DataFrame, current: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Share of missing values per feature in both periods. A positive change means more is missing now."""
    report = pd.DataFrame(
        {"missing_reference": reference[cols].isna().mean(), "missing_current": current[cols].isna().mean()}
    )
    report["change"] = report["missing_current"] - report["missing_reference"]
    return report.rename_axis("feature")


def calibration_ratio(p, y) -> float:
    """Predicted defaults divided by actual defaults. 1.0 is perfect."""
    y = np.asarray(y)
    return float(np.sum(p) / y.sum()) if y.sum() > 0 else float("nan")
