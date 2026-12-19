"""Scoring API.

uvicorn credit_risk.api:app --reload
"""

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import label
from .model import CreditModel

app = FastAPI(title="Explainable credit risk", version="0.1.0")


@lru_cache
def get_model() -> CreditModel:
    path = os.getenv("MODEL_PATH", "models/credit_ebm.joblib")
    if not os.path.exists(path):
        raise HTTPException(503, f"No model at {path}. Run: python -m credit_risk.train --data <applications.parquet>")
    return CreditModel.load(path)


class Application(BaseModel):
    features: dict[str, float | str | None] = Field(
        default_factory=dict,
        examples=[{"totalsettled_863A": 24100.0, "lastst_736L": "A"}],
        description="Any subset of the model's features. Missing ones are treated as unknown.",
    )


class Reason(BaseModel):
    feature: str
    label: str = Field(description="Readable name, or the feature code if its meaning is unclear.")
    value: float | str | None
    effect: float = Field(description="Contribution to the log-odds of default. Positive raises risk.")


class Score(BaseModel):
    risk: float
    decision: str
    reasons: list[Reason]
    ignored_fields: list[str]


@app.get("/health")
def health() -> dict:
    m = get_model()
    return {"status": "ok", "version": m.version, "features": len(m.features), "versions": m.versions}


@app.get("/features")
def features() -> dict:
    m = get_model()
    return {"features": m.features, "categorical": m.categories, "defaults": m.defaults}


@app.post("/score", response_model=Score)
def score(application: Application) -> Score:
    m = get_model()
    record = application.features
    risk = float(m.predict([record])[0])
    reasons = [
        Reason(
            feature=r["feature"],
            label=label(r["feature"]),
            value=None if r["value"] != r["value"] else r["value"],
            effect=r["effect"],
        )
        for r in m.explain([record])[0]
    ]
    return Score(
        risk=risk, decision=m.decide([record])[0], reasons=reasons, ignored_fields=sorted(set(record) - set(m.features))
    )
