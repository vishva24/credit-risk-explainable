"""Train the final EBM from applications.parquet, log it to MLflow and save it.

    python -m credit_risk.train --data data/applications.parquet
    python -m credit_risk.train --data data/applications.parquet --version v2   # with the availability check

The test weeks are never used here. Final test results live in notebook 3.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .config import (
    AMOUNT,
    CUTOFF,
    LOSS,
    MARGIN,
    MODEL_PATHS,
    N_FEATURES,
    SEED,
    TARGET_APPROVE,
    TARGET_REJECT,
)
from .data import load_applications
from .decision import automation_rate, bands, profit_pct
from .features import check_availability, prepare, rank_features
from .model import CreditModel, fit_ebm


def report_path(out: str | Path) -> Path:
    """The availability report is saved next to the model."""
    return Path(out).with_name(f"{Path(out).stem}_availability.csv")


def train(data: str, out: str | None = None, n_features: int = N_FEATURES, version: str = "v1") -> CreditModel:
    """v1 ranks all features; v2 first drops those that stopped being collected."""
    out = out or MODEL_PATHS[version]
    ds = load_applications(data)
    cols, dropped = ds.features, {}
    if version == "v2":
        report = check_availability(ds)
        cols = [c for c in ds.features if not report.loc[c, "dropped"]]
        shares = report.loc[report["dropped"], ["missing_reference", "missing_current"]]
        dropped = shares.set_axis(["train", "early"], axis=1).to_dict("index")
        report_path(out).parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(report_path(out))
    features = rank_features(ds, cols)[:n_features]
    categorical = [c for c in features if c in ds.categorical]
    ebm = fit_ebm(prepare(ds.parts["train"], features, ds.categorical), ds.y("train"), categorical)

    valid = ds.parts["valid"]
    p = ebm.predict_proba(prepare(valid, features, ds.categorical))[:, 1]
    y = ds.y("valid")
    low, high = bands(p, y)
    amount = valid[AMOUNT].fillna(ds.parts["train"][AMOUNT].median()) if AMOUNT in valid else np.ones(len(y))
    metrics = {
        "valid_auc": roc_auc_score(y, p),
        "valid_pr_auc": average_precision_score(y, p),
        "valid_brier": brier_score_loss(y, p),
        "valid_profit_pct": profit_pct(p, y, amount),
        "valid_automation_rate": automation_rate(p, low, high),
    }
    numeric = [c for c in features if c not in categorical]
    model = CreditModel(
        ebm=ebm,
        features=features,
        categorical=categorical,
        categories={c: [str(v) for v in ds.parts["train"][c].cat.categories] for c in categorical},
        defaults=ds.parts["train"][numeric].median().to_dict(),
        cutoff=CUTOFF,
        low=low,
        high=high,
        metrics=metrics,
        modes={c: str(v.iloc[0]) for c in categorical if len(v := ds.parts["train"][c].mode())},
        version=version,
        dropped=dropped,
    )
    model.save(out)
    return model


def log_to_mlflow(model: CreditModel, out: str, tracking_uri: str, register: bool) -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("explainable-credit-risk")
    with mlflow.start_run(run_name="ebm-final"):
        mlflow.log_params(
            {
                "model": "EBM",
                "version": model.version,
                "n_features": len(model.features),
                "seed": SEED,
                "margin": MARGIN,
                "loss": LOSS,
                "cutoff": round(CUTOFF, 4),
                "target_approve": TARGET_APPROVE,
                "target_reject": TARGET_REJECT,
                "auto_approve_below": round(model.low, 4),
                "auto_reject_above": round(model.high, 4),
            }
        )
        mlflow.log_metrics(model.metrics)
        info = {"features": model.features, "versions": model.versions, "dropped": model.dropped}
        mlflow.log_dict(info, "model_info.json")
        mlflow.log_artifact(out)
        if model.version != "v1" and report_path(out).exists():
            mlflow.log_artifact(str(report_path(out)))
        if register:
            from .mlflow_model import CreditPyfunc

            mlflow.pyfunc.log_model(
                "model", python_model=CreditPyfunc(), artifacts={"model": out}, registered_model_name="credit-ebm"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="applications.parquet from notebook 1")
    parser.add_argument("--from-model", help="skip training: log an existing model file (e.g. trained on Kaggle)")
    parser.add_argument("--version", choices=list(MODEL_PATHS), default="v1", help="v2 adds the availability check")
    parser.add_argument("--out", help="where to save the model (default: models/credit_ebm.joblib, v2: ..._v2.joblib)")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--register", action="store_true", help="also register the model in the MLflow registry")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()
    args.out = args.out or MODEL_PATHS[args.version]

    if args.from_model:
        model, args.out = CreditModel.load(args.from_model), args.from_model
        print(f"Loaded {args.out}, trained with {model.versions}")
    elif args.data:
        model = train(args.data, args.out, version=args.version)
    else:
        parser.error("give --data to train, or --from-model to log an existing model")
    if model.version != "v1":
        print(f"Dropped by the availability check: {len(model.dropped)} features")
        for c, share in model.dropped.items():
            print(f"  {c}: {share['train']:.1%} missing in train weeks, {share['early']:.1%} in early weeks")
        if not report_path(args.out).exists():
            print(f"No availability report at {report_path(args.out)}, so it will not be logged")
    print(json.dumps({k: round(v, 4) for k, v in model.metrics.items()}, indent=2))
    print(f"Saved {Path(args.out)}; auto-approve if risk <= {model.low:.2%}, auto-reject if risk >= {model.high:.2%}")
    if not args.no_mlflow:
        log_to_mlflow(model, args.out, args.tracking_uri, args.register)
        print("Logged to MLflow. Look at it with: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
