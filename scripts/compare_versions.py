"""Compare model v1 and v2 on the validation weeks.

    python scripts/compare_versions.py --data data/applications.parquet

The metrics come from the model files. The 95% ranges need the applications themselves, so without the data file they
are skipped. Only the validation rows and the columns the models use are loaded, which fits on a small laptop.

Only the validation weeks are used. The test weeks were used once, for the final result of
v1. Using them again to choose between versions would turn them into a second validation set, and the test result would
no longer be an honest estimate. So they are not used here.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import AMOUNT, MODEL_PATHS, SEED, label
from credit_risk.decision import automation_rate, profit_pct
from credit_risk.features import prepare
from credit_risk.model import CreditModel

METRICS = {
    "valid_auc": "AUC",
    "valid_pr_auc": "PR-AUC",
    "valid_brier": "Brier (lower is better)",
    "valid_profit_pct": "Profit %",
    "valid_automation_rate": "Automation rate",
}


def compare(v1: CreditModel, v2: CreditModel) -> pd.DataFrame:
    table = pd.DataFrame({m.version: {name: m.metrics[k] for k, name in METRICS.items()} for m in (v1, v2)})
    table["change"] = table[v2.version] - table[v1.version]
    return table


def load_valid(path: str | Path, models: list[CreditModel]) -> pd.DataFrame:
    """Validation weeks only. Missing amounts get the training median, as in train.py."""
    cols = sorted({"target", AMOUNT}.union(*(m.features for m in models)))
    valid = pd.read_parquet(path, columns=cols, filters=[("split", "==", "valid")])
    train_amount = pd.read_parquet(path, columns=[AMOUNT], filters=[("split", "==", "train")])[AMOUNT]
    return valid.assign(amount=valid[AMOUNT].fillna(train_amount.median()))


def predict(m: CreditModel, d: pd.DataFrame) -> np.ndarray:
    """Same as m.predict, but for a whole table at once. Categories not seen in training become 'missing'."""
    known = {c: d[c].astype(object).where(d[c].astype(str).isin(m.categories[c])) for c in m.categorical}
    return m.ebm.predict_proba(prepare(d.assign(**known), m.features, m.categorical))[:, 1]


def check_metrics(m: CreditModel, p, y, amount) -> None:
    """The data must give the metrics stored in the model, otherwise it is not the file the model was trained on."""
    now = {"valid_profit_pct": profit_pct(p, y, amount), "valid_automation_rate": automation_rate(p, m.low, m.high)}
    for k, v in now.items():
        if not np.isclose(v, m.metrics[k], rtol=0, atol=1e-3):
            raise ValueError(f"{m.version}: {METRICS[k]} is {v:.4f} here but {m.metrics[k]:.4f} in the model file")


def paired_bootstrap(v1: CreditModel, v2: CreditModel, p1, p2, y, amount, n: int = 1000, seed: int = SEED):
    """Difference v2 - v1 with its 95% range. Each resample takes the same applications for both models.

    The decision bands stay fixed, so the range does not include the uncertainty of choosing them.
    """

    def difference(i) -> tuple[float, float]:
        return (
            profit_pct(p2[i], y[i], amount[i]) - profit_pct(p1[i], y[i], amount[i]),
            automation_rate(p2[i], v2.low, v2.high) - automation_rate(p1[i], v1.low, v1.high),
        )

    rng = np.random.default_rng(seed)
    samples = [difference(rng.integers(0, len(y), len(y))) for _ in range(n)]
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    names = [METRICS["valid_profit_pct"], METRICS["valid_automation_rate"]]
    return pd.DataFrame({"v2 - v1": difference(np.arange(len(y))), "95% low": low, "95% high": high}, index=names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v1", default=MODEL_PATHS["v1"])
    parser.add_argument("--v2", default=MODEL_PATHS["v2"])
    parser.add_argument("--data", default="data/applications.parquet", help="file made by notebook 1")
    args = parser.parse_args()
    for version, path in (("v1", args.v1), ("v2", args.v2)):
        if not Path(path).exists():
            parser.error(f"no {version} model at {path}; train it on Kaggle first, see notebooks/train_on_kaggle.md")
    v1, v2 = CreditModel.load(args.v1), CreditModel.load(args.v2)
    if (v1.version, v2.version) != ("v1", "v2"):
        parser.error(f"expected a v1 and a v2 model, got {v1.version} and {v2.version}")

    print("Validation weeks only\n")
    print(compare(v1, v2).to_string(float_format="{:.4f}".format))
    if Path(args.data).exists():
        d = load_valid(args.data, [v1, v2])
        y, amount = d["target"].to_numpy(), d["amount"].to_numpy(float)
        p1, p2 = predict(v1, d), predict(v2, d)
        check_metrics(v1, p1, y, amount)
        check_metrics(v2, p2, y, amount)
        print(f"\nPaired bootstrap: {len(y):,} applications, resampled 1,000 times")
        print(paired_bootstrap(v1, v2, p1, p2, y, amount).to_string(float_format="{:+.4f}".format))
        print("If the range includes 0, there is no clear difference.")
    else:
        print(f"\nNo data at {args.data}, so the 95% ranges are skipped. Give the file from notebook 1 with --data.")
    print(f"\nDropped in v2 by the availability check: {len(v2.dropped)} features (* = used by v1)")
    for c, share in v2.dropped.items():
        mark = "*" if c in v1.features else " "
        print(f"{mark} {c} ({label(c)}): missing {share['train']:.1%} in train, {share['early']:.1%} in early weeks")


if __name__ == "__main__":
    main()
