"""Compare model v1 and v2 on the validation weeks.

    python scripts/compare_versions.py

Only the validation metrics stored in the model files are shown. The test weeks were used once, for the final result of
v1. Using them again to choose between versions would turn them into a second validation set, and the test result would
no longer be an honest estimate. So they are not used here.
"""

import argparse
from pathlib import Path

import pandas as pd

from credit_risk.config import MODEL_PATHS, label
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v1", default=MODEL_PATHS["v1"])
    parser.add_argument("--v2", default=MODEL_PATHS["v2"])
    args = parser.parse_args()
    for version, path in (("v1", args.v1), ("v2", args.v2)):
        if not Path(path).exists():
            parser.error(f"no {version} model at {path}; train it on Kaggle first, see notebooks/train_on_kaggle.md")
    v1, v2 = CreditModel.load(args.v1), CreditModel.load(args.v2)
    if (v1.version, v2.version) != ("v1", "v2"):
        parser.error(f"expected a v1 and a v2 model, got {v1.version} and {v2.version}")

    print("Validation weeks only\n")
    print(compare(v1, v2).to_string(float_format="{:.4f}".format))
    print(f"\nDropped in v2 by the availability check: {len(v2.dropped)} features (* = used by v1)")
    for c, share in v2.dropped.items():
        mark = "*" if c in v1.features else " "
        print(f"{mark} {c} ({label(c)}): missing {share['train']:.1%} in train, {share['early']:.1%} in early weeks")


if __name__ == "__main__":
    main()
