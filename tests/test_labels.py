from pathlib import Path

import pytest

from credit_risk.config import LABELS, UNCLEAR
from credit_risk.model import CreditModel

REAL_MODEL = Path(__file__).resolve().parents[1] / "models" / "credit_ebm.joblib"


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="the trained model is not in the repository")
def test_every_model_feature_is_labelled_or_listed_as_unclear():
    features = set(CreditModel.load(REAL_MODEL).features)
    assert features - set(LABELS) - set(UNCLEAR) == set()


def test_labels_are_short_and_unique():
    assert all(0 < len(text.split()) <= 6 for text in LABELS.values())
    assert len(set(LABELS.values())) == len(LABELS)  # two features must not look the same in the demo
    assert not set(LABELS) & set(UNCLEAR)
