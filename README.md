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

## Finding: features that stopped being collected
Monitoring showed that two of the 30 features in the first model (v1) are not collected all the time:

| Feature | Meaning | What happened |
| --- | --- | --- |
| `pmtssum_45A` | Total tax deductions | About 22% missing in weeks 0-39, 100% missing from week 40 |
| `requesttype_4525192L` | Tax authority request type | Empty in weeks 0-29, filled in weeks 35-64, empty again from about week 67 |

**Why the ranking was fooled.** Training runs to about week 50, so `pmtssum_45A` was already gone before training ended.
Features are ranked by mean absolute SHAP value on the early-stopping weeks that follow. There every applicant had the
value "missing", which the model scores differently from the training average. So everyone got the same large effect and
the feature looked important, although it could no longer tell two applicants apart.

**What v2 changes.** Before ranking, `--version v2` compares the share of missing values in the training and
early-stopping weeks. It drops a feature if at least 95% is missing in the early-stopping weeks, or if the share moved by
30 percentage points or more in either direction. Both limits are assumptions, set in `config.py`. The report is saved
next to the model. v1 is kept unchanged, and the two are compared on the validation weeks only
(`scripts/compare_versions.py`), because the test weeks were already used once for v1.

**What v2 cannot catch.** The check sees only training and early-stopping weeks. That is enough for `pmtssum_45A`, but it
cannot see that `requesttype_4525192L` disappeared around week 67, after go-live. The check may still drop it for another
reason: it was 62% missing in training, and *appearing* also counts as a change. The saved report shows whether it did.
Either way, only live monitoring can catch a feature that disappears later. The rule: run `availability_report` (in
`monitoring.py`) on the training weeks against each new period, and raise an alert when a feature's missing share jumps
by 30 points or more. For `requesttype_4525192L`, going from 62% to 100% missing would have triggered it.

## How it runs
| Part | File |
| --- | --- |
| Training + MLflow tracking | `src/credit_risk/train.py` |
| Compare v1 and v2 (validation weeks) | `scripts/compare_versions.py` |
| Scoring API (FastAPI) | `src/credit_risk/api.py` |
| Interactive demo (Streamlit) | `app/streamlit_app.py` |
| Tests + CI | `tests/`, `.github/workflows/ci.yml` |

```bash
pip install -e ".[all]"
python -m credit_risk.train --data data/applications.parquet --register   # file made by notebook 1
python -m credit_risk.train --data data/applications.parquet --version v2   # with the availability check
python scripts/compare_versions.py                                         # needs both model files
mlflow ui --backend-store-uri sqlite:///mlflow.db                          # http://127.0.0.1:5000
pytest
uvicorn credit_risk.api:app --reload                            # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```

### Low on RAM? Train on Kaggle
Feature ranking loads about 200 columns. On a small laptop, run training in a Kaggle notebook (see
`notebooks/train_on_kaggle.md`), download the model into `models/`, then log it locally:

```bash
python -m credit_risk.train --from-model models/credit_ebm.joblib --register      # v1
python -m credit_risk.train --from-model models/credit_ebm_v2.joblib --register   # v2
```

Set `MODEL_PATH=models/credit_ebm_v2.joblib` to use v2 in the API and the demo; the default is v1.

## Limits
- Only loans with a known outcome are in the data; earlier rejected applicants may behave differently.
- Profit is simplified (no interest over time, fees or partial repayment); margin and loss are assumptions.
- <!-- TODO: label delay assumption in monitoring -->

## How I used AI agents
<!-- TODO: what you used them for, and where they failed and your checks caught it -->

The Kaggle data and models trained on it are not in this repository; see the competition rules.
