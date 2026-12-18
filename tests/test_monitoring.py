import numpy as np
import pandas as pd

from credit_risk.monitoring import calibration_ratio, make_binner, psi


def test_psi_is_small_for_same_data_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(size=5000))
    ids, n = make_binner(ref)
    assert psi(ids(ref), ids(pd.Series(rng.normal(size=5000))), n) < 0.02
    assert psi(ids(ref), ids(pd.Series(rng.normal(1.0, 1, 5000))), n) > 0.25


def test_psi_handles_categories_and_missing():
    ref = pd.Series(["a", "b", None, "c"] * 100)
    ids, n = make_binner(ref)
    assert psi(ids(ref), ids(ref), n) < 1e-9


def test_calibration_ratio():
    assert calibration_ratio(np.array([0.1, 0.1]), np.array([0, 1])) == 0.2
