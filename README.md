# Explainable credit risk: what does an explainable model cost?

> **Headline (fill in from notebook 3):** On later, unseen weeks, a fully explainable model (EBM, 30 features) ranked
> customers almost as well as LightGBM and gave up about 0.6% of profit.

<!-- TODO: add 2-3 charts from the notebooks to docs/ and show them here -->

## The question
A lender can use a black-box model or one it can fully explain to customers and regulators. How much profit does
explainability cost? Data: Kaggle *Home Credit – Credit Risk Model Stability*, a 20% sample stratified by week,
split by time into train, early stopping, validation and a test set used once.

## Results
<!-- TODO: final test table from notebook 3 -->

| Model | Test AUC | Profit % | Cost vs LightGBM |
| --- | --- | --- | --- |
| EBM, 30 features | TODO | TODO | TODO |
| LightGBM, all features | TODO | TODO | – |

## What I found
- <!-- TODO: district feature removed: better and fairer -->
- <!-- TODO: fairness and calibration by group -->
- <!-- TODO: default rate halved in the test weeks; monitoring and recalibration (notebook 4) -->

## How it runs
| Part | File |
| --- | --- |
| Training + MLflow tracking | `src/credit_risk/train.py` |
| Scoring API (FastAPI) | `src/credit_risk/api.py` |
| Interactive demo (Streamlit) | `app/streamlit_app.py` |
| Tests + CI | `tests/`, `.github/workflows/ci.yml` |

```bash
pip install -e ".[all]"
python -m credit_risk.train --data data/applications.parquet --register   # file made by notebook 1
mlflow ui --backend-store-uri sqlite:///mlflow.db                          # http://127.0.0.1:5000
pytest
uvicorn credit_risk.api:app --reload                            # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```

### Low on RAM? Train on Kaggle
Feature ranking loads about 200 columns. On a small laptop, run training in a Kaggle notebook (see
`notebooks/train_on_kaggle.md`), download `credit_ebm.joblib` into `models/`, then log it locally:

```bash
python -m credit_risk.train --from-model models/credit_ebm.joblib --register
```

## Limits
- Only loans with a known outcome are in the data; earlier rejected applicants may behave differently.
- Profit is simplified (no interest over time, fees or partial repayment); margin and loss are assumptions.
- <!-- TODO: label delay assumption in monitoring -->

## How I used AI agents
<!-- TODO: what you used them for, and where they failed and your checks caught it -->

The Kaggle data and models trained on it are not in this repository; see the competition rules.
