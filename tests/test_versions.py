"""The availability check, and what it does and does not change between v1 and v2."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from credit_risk.data import Dataset
from credit_risk.features import check_availability
from credit_risk.model import CreditModel
from credit_risk.train import report_path

REAL_MODEL = Path(__file__).resolve().parents[1] / "models" / "credit_ebm.joblib"


def part(**missing: float) -> pd.DataFrame:
    """100 rows, with the given share of each column missing."""
    return pd.DataFrame({c: np.where(np.arange(100) < round(100 * s), np.nan, 1.0) for c, s in missing.items()})


def test_drop_rule():
    parts = {
        "train": part(steady=0.10, gone=0.40, mostly_empty=0.90, appeared=0.70, small_change=0.10),
        "early": part(steady=0.10, gone=1.00, mostly_empty=0.96, appeared=0.10, small_change=0.35),
    }
    # no valid or test weeks here: the check would fail if it looked at them
    report = check_availability(Dataset(parts, list(parts["train"]), []))
    assert list(report.index[report["dropped"]]) == ["gone", "mostly_empty", "appeared"]


def test_v1_training_drops_nothing(model_path):
    m = CreditModel.load(model_path)
    assert m.version == "v1"
    assert m.dropped == {}
    assert "gone_A" in m.features  # the ranking is fooled, as it was for the real v1
    assert not report_path(model_path).exists()


def test_v2_training_drops_the_feature_that_disappeared(model_v2_path):
    m = CreditModel.load(model_v2_path)
    assert m.version == "v2"
    assert list(m.dropped) == ["gone_A"]
    assert m.dropped["gone_A"]["early"] == 1.0
    assert "gone_A" not in m.features
    report = pd.read_csv(report_path(model_v2_path), index_col="feature")
    assert list(report.index[report["dropped"]]) == ["gone_A"]


def test_model_files_without_version_still_load(model_path, tmp_path):
    m = CreditModel.load(model_path)
    for name in ("version", "dropped"):
        del m.__dict__[name]  # what a file saved before these fields existed contains
    joblib.dump(m, tmp_path / "old.joblib")
    old = CreditModel.load(tmp_path / "old.joblib")
    assert old.version == "v1"
    assert old.dropped == {}
    assert 0 < old.predict([{}])[0] < 1


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="the trained model is not in the repository")
def test_the_real_v1_file_still_loads():
    m = CreditModel.load(REAL_MODEL)
    assert (m.version, m.dropped) == ("v1", {})
    assert 0 < m.predict([{}])[0] < 1
