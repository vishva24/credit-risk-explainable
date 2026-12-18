import numpy as np

from credit_risk.decision import automation_rate, bands, outcome, profit_pct


def test_bands_meet_quality_rules():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.5, 20000)
    y = (rng.random(20000) < p).astype(int)
    low, high = bands(p, y, 0.05, 0.30)
    assert low < high
    assert y[p <= low].mean() <= 0.05
    assert y[p >= high].mean() >= 0.30


def test_outcome_and_automation():
    p = np.array([0.01, 0.10, 0.50])
    assert list(outcome(p, 0.02, 0.40)) == ["auto-approve", "review", "auto-reject"]
    assert automation_rate(p, 0.02, 0.40) == 2 / 3


def test_profit():
    # two loans of 100: one repaid and approved (+10), one default and approved (-60)
    assert profit_pct([0.0, 0.0], [0, 1], [100, 100], cutoff=0.5) == -25.0
    assert profit_pct([0.0, 0.9], [0, 1], [100, 100], cutoff=0.5) == 5.0
