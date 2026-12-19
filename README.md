# Explainable credit risk

How much profit does a lender give up by using a credit model it can fully explain?

**Answer:** about 0.6%. On unseen weeks, an explainable boosting machine (EBM) with 30 features ranked applicants
almost as well as LightGBM and earned 0.05 percentage points less profit.

## Final test

Newest 20% of weeks, used once after all choices were fixed. Default rate: 2.17%.

| Model | AUC | PR-AUC | Approved | Default rate of approved | Profit % |
| --- | --- | --- | --- | --- | --- |
| Approve everybody | – | – | 100% | 2.17% | 8.20 |
| EBM, 30 features | 0.784 | 0.091 | 98.0% | 1.92% | 8.25 |
| LightGBM, all features | 0.807 | 0.108 | 96.7% | 1.74% | 8.31 |

Cost of the EBM: 0.050 points of profit (95% range −0.006 to +0.104).

## Findings

- **Removing the top feature improved the model.** The customer's district ranked first by gain, but validation AUC
  rose from 0.794 to 0.802 without it. It was also a fairness risk, so it was removed.
- **Sensitive inputs cost nothing measurable.** Age, sex, income type and marital status are not model inputs.
  Removing the last two lowered AUC from 0.802 to 0.795 with no measurable change in profit.
- **Equal treatment is not equal accuracy.** Women and men were approved at the same rate (98.0%), but the model
  predicted 2.79% risk for women against 1.86% actual, and 2.87% for men against 2.74% actual.
- **EBM reasons are more stable.** Retrained with different seeds, the EBM kept 2.91 of a rejected applicant's top 3
  reasons; LightGBM with SHAP kept 2.73.
- **85% of test applications need no human review.** Auto-approved applicants defaulted 2% of the time or less
  overall, but 2.71% for applicants under 30.
- **A data source stopped arriving.** From week 64 the default rate fell from about 5% to 2%, and tax-authority
  features stopped arriving. The model used three of them. With an 8-week delay before outcomes are known, the
  calibration alert fired in week 81.
- **Version 2 drops inputs whose availability changed.** On validation weeks it matches v1's AUC, automates 1.9
  points more (95% range +1.6 to +2.3) and earns 0.11 points less (−0.20 to −0.02). v1 remains the tested model.

## Method

- **Data:** Kaggle [Home Credit – Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability),
  20% of applications sampled within each of 92 weeks.
- **Split by time:** train (first 55% of weeks), early stopping (10%), validation (15%), test (20%).
- **Models:** logistic regression, EBM (30 features, no interactions) and LightGBM.
- **Decision:** approve if predicted risk < margin / (margin + loss) = 14.3%, assuming a 10% margin and a 60% loss.
  For automation, auto-approve while auto-approved applicants default ≤ 2%, and auto-reject while auto-rejected
  applicants default ≥ 25%. Everything in between goes to review.
- **Uncertainty:** paired bootstrap, 1,000 resamples.
- **Monitoring:** weekly PSI on inputs and scores, and predicted vs actual defaults on weeks with known outcomes.

## Repository

| Path | Contents |
| --- | --- |
| `notebooks/` | 01 data and baseline · 02 EBM and profit · 03 fairness and final test · 04 automation and monitoring |
| `src/credit_risk/` | data loading, feature ranking, availability check, model, decisions, monitoring, training |
| `src/credit_risk/api.py` | FastAPI: `/health`, `/features`, `/score` |
| `app/streamlit_app.py` | Demo: change an applicant, see the decision and its reasons |
| `scripts/compare_versions.py` | v1 vs v2 on validation weeks, with bootstrap ranges |
| `tests/` | Unit and API tests on synthetic data |

## Usage

```bash
pip install -e ".[all]"
pytest
```

Train on Kaggle (see `notebooks/train_on_kaggle.md`), download the model to `models/`, then:

```bash
python -m credit_risk.train --from-model models/credit_ebm.joblib --register   # log to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
uvicorn credit_risk.api:app --reload                                         # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
python scripts/compare_versions.py --data data/applications.parquet
```

## Limits

- Only loans with a known outcome are in the data. Applicants rejected in the past may behave differently.
- Profit ignores interest over time, fees and partial repayment. Margin and loss are assumptions.
- The 8-week outcome delay is an assumption; real defaults often take longer to appear.
- Results come from a 20% sample.

## Use of AI tools

Code and notebooks were written with Claude and Claude Code. I set the project question, ran the experiments,
reviewed the code and results, and made the modelling decisions.

Kaggle data and models trained on it are not included, in line with the competition rules.