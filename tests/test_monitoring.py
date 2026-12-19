import numpy as np
import pandas as pd

from credit_risk.monitoring import availability_report, calibration_ratio, make_binner, psi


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


def test_availability_report_shows_a_column_that_disappears():
    reference = pd.DataFrame({"gone": [1.0, 2.0, 3.0, None], "grade": ["a", None, "b", "b"]})
    current = pd.DataFrame({"gone": [None, None], "grade": ["a", None]}, dtype=object)
    report = availability_report(reference, current, ["gone", "grade"])
    assert report.loc["gone"].to_dict() == {"missing_reference": 0.25, "missing_current": 1.0, "change": 0.75}
    assert report.loc["grade"].to_dict() == {"missing_reference": 0.25, "missing_current": 0.5, "change": 0.25}
