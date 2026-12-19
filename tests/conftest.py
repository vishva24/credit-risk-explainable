"""Made-up data with the same layout as applications.parquet, so tests never need the Kaggle data."""

import numpy as np
import pandas as pd
import pytest


def make_applications(n: int = 12000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3))
    risk = 1 / (1 + np.exp(3.2 - 1.2 * z[:, 0] - 0.6 * z[:, 1]))
    week = np.sort(rng.integers(0, 40, n))
    d = {
        "case_id": np.arange(n),
        "date_decision": pd.Timestamp("2020-01-01"),
        "MONTH": 1,
        "WEEK_NUM": week,
        "target": (rng.random(n) < risk).astype(int),
        "split": np.select([week < 22, week < 26, week < 32], ["train", "early", "valid"], "test"),
        "audit_sex": rng.choice(["F", "M"], n),
        "audit_age": rng.uniform(20, 70, n),
    }
    for k in range(12):
        v = z[:, k % 3] + rng.normal(size=n) * (0.5 + k / 4)
        v[rng.random(n) < 0.1] = np.nan
        d[f"num{k}_A"] = v.astype("float32")
    d["credamount_770A"] = rng.gamma(2, 2e4, n).astype("float32")
    d["grade_M"] = np.where(z[:, 0] > 0.5, "high", np.where(z[:, 0] < -0.5, "low", "mid"))
    d["person_incometype"] = rng.choice(["EMPLOYED", "RETIRED"], n)  # sensitive: must be dropped
    # a strong feature that stops being collected before the training weeks end, like pmtssum_45A
    gone = z[:, 0] + np.random.default_rng(seed + 1).normal(size=n) * 0.3
    d["gone_A"] = np.where(week < 18, gone, np.nan).astype("float32")
    return pd.DataFrame(d)


@pytest.fixture(scope="session")
def data_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "applications.parquet"
    make_applications().to_parquet(path)
    return path


@pytest.fixture(scope="session")
def model_path(data_path, tmp_path_factory):
    from credit_risk.train import train

    path = tmp_path_factory.mktemp("models") / "credit_ebm.joblib"
    train(str(data_path), str(path), n_features=8)
    return path


@pytest.fixture(scope="session")
def model_v2_path(data_path, tmp_path_factory):
    from credit_risk.train import train

    path = tmp_path_factory.mktemp("models_v2") / "credit_ebm_v2.joblib"
    train(str(data_path), str(path), n_features=8, version="v2")
    return path
