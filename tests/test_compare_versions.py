import numpy as np
import pytest
from compare_versions import check_metrics, load_valid, paired_bootstrap, predict

from credit_risk.model import CreditModel


@pytest.fixture(scope="module")
def scored(data_path, model_path, model_v2_path):
    v1, v2 = CreditModel.load(model_path), CreditModel.load(model_v2_path)
    d = load_valid(data_path, [v1, v2])
    return v1, v2, predict(v1, d), predict(v2, d), d["target"].to_numpy(), d["amount"].to_numpy(float)


def test_validation_data_gives_the_stored_metrics(scored):
    v1, v2, p1, p2, y, amount = scored
    check_metrics(v1, p1, y, amount)
    check_metrics(v2, p2, y, amount)
    with pytest.raises(ValueError, match="in the model file"):
        check_metrics(v1, np.zeros(len(y)), y, amount)


def test_paired_bootstrap(scored):
    v1, v2, p1, p2, y, amount = scored
    table = paired_bootstrap(v1, v2, p1, p2, y, amount, n=200)
    assert table.loc["Profit %", "v2 - v1"] == pytest.approx(
        v2.metrics["valid_profit_pct"] - v1.metrics["valid_profit_pct"]
    )
    assert (table["95% low"] < table["95% high"]).all()
    assert table.equals(paired_bootstrap(v1, v2, p1, p2, y, amount, n=200))  # fixed seed
    # paired: a model compared with itself differs by exactly 0 in every resample
    assert (paired_bootstrap(v1, v1, p1, p1, y, amount, n=20) == 0).all(axis=None)
