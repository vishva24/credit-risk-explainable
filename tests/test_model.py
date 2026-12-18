import numpy as np
import pandas as pd

from credit_risk.model import CreditModel


def test_training_drops_sensitive_features(model_path):
    m = CreditModel.load(model_path)
    assert "person_incometype" not in m.features
    assert not any(c.startswith("audit_") for c in m.features)
    assert m.metrics["valid_auc"] > 0.6


def test_explanation_adds_up_to_the_score(model_path):
    m = CreditModel.load(model_path)
    record = {c: m.defaults.get(c) for c in m.features}
    X = m.frame([record])
    total = m.ebm.eval_terms(X)[0].sum() + float(np.ravel(m.ebm.intercept_)[0])
    assert abs(1 / (1 + np.exp(-total)) - m.predict([record])[0]) < 1e-6


def test_unknown_inputs_are_handled(model_path):
    m = CreditModel.load(model_path)
    p = m.predict([{}, {"grade_M": "never seen"}, {"not_a_feature": 1}])
    assert np.all((p > 0) & (p < 1))


def test_modes_are_the_most_common_training_values(model_path, data_path):
    m = CreditModel.load(model_path)
    df = pd.read_parquet(data_path)
    train = df[df["split"] == "train"]
    assert "grade_M" in m.categorical
    assert m.modes == {c: train[c].value_counts().index[0] for c in m.categorical}


def test_model_files_without_modes_still_load(model_path):
    m = CreditModel.load(model_path)
    state = {k: v for k, v in m.__dict__.items() if k != "modes"}
    old = CreditModel.__new__(CreditModel)
    old.__setstate__(state)
    assert old.modes == {}
