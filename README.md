# PSX Volatility Explainer

Predicts whether an individual PSX (Pakistan Stock Exchange) stock's realised
volatility over the next 21 trading days will be **high** — above the
training set's 67th percentile — and explains each prediction with SHAP and
LIME.

**Live app:** https://stock-volatility-prediction.streamlit.app/

## Overview

- **Unit of prediction:** one stock, on one date.
- **Target:** forward 21-trading-day realised volatility, binarised at the
  training set's 67th percentile (label threshold ≈ 0.0281).
- **Deployed model:** XGBoost, the black-box model the app serves and explains.
  It was compared with logistic regression and random forest (the candidates)
  and with two benchmarks, a naive persistence rule and HAR-RV (a 3-input
  logistic regression). On validation PR-AUC all five models fall within about
  0.03 of each other (XGBoost and random forest are tied, and HAR-RV is
  marginally higher), so the black-box gain is small. XGBoost is deployed
  because the project requires a black-box model; see
  `experiments/model_results.json` and the trade-off discussion in the report.
- **Data:** PSX daily prices (2016–2026) from the
  [shessols/psx-market-data-platform](https://github.com/shessols/psx-market-data-platform)
  dataset, cross-checked against Yahoo Finance, plus USD/PKR and Brent crude
  macro features. See `PLAN.md` and `data/SOURCES.md` for the full sourcing
  rationale, including survivorship-bias and licensing caveats. Raw price
  data is **not** committed to this repo (see `.gitignore`); only derived
  features and a small sample needed by the app are.
- **Explainability:** SHAP (`TreeExplainer`) and LIME, both fitted on the
  frozen training data and saved as artifacts so the app only loads them —
  it never retrains.

## Repo structure

```
app/streamlit_app.py     Streamlit app (loads artifacts, predicts, explains)
src/                      App-facing library code (artifact loading, explain logic)
notebooks/                Data collection, cleaning, modelling, explanation notebooks
artifacts/                Saved model, explainers, schema, sample rows, metadata
experiments/              Model comparison, tuning trials, trade-off analysis,
                          explanation evaluation (30 test rows, LIME seed check)
tests/                    Tests for data, validation, artifacts, explanations and the app
data/                     Interim/processed features (raw prices excluded)
PLAN.md                   Full project plan and data-source rationale
```

## Running locally

```bash
git clone https://github.com/nvkhb4/stock-volatility-prediction.git
cd stock-volatility-prediction
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Built and tested on Python 3.13 (see comments in `requirements.txt`). The saved
LIME explainer (`artifacts/lime_explainer.dill`) is a pickle and can fail on
another Python version. If it does, the app rebuilds the same explainer from
`artifacts/lime_training_data.parquet`; the footer of the app says which one
was used.

The app only loads pre-built artifacts from `artifacts/`; it does not train
anything. To rebuild those artifacts from the frozen modelling data and
trained model:

```bash
python src/build_artifacts.py
```

## Running the tests

```bash
pip install pytest
python -m pytest
```

The tests check the target and split logic, input validation, that the saved
artifacts load and are not stale, SHAP reconstruction on the probability scale,
LIME repeatability, and that the app runs end to end.

## Model details

See `artifacts/metadata.json` for exact versions, feature-data hashes, the
decision cutoff, and test metrics (ROC-AUC ≈ 0.75, PR-AUC ≈ 0.69 for the
deployed XGBoost model, against a test base rate of about 40% high). All
trained models, the benchmarks and their validation and test results are in
`experiments/model_results.json`; the tuning trials are the `*_trials.csv`
files in `experiments/`.

The black-box vs. interpretable trade-off and within-stock AUC are in
`experiments/tradeoff_results.json` (`python src/tradeoff_analysis.py`). The SHAP/LIME
evaluation on 30 random test rows, the three case studies and the 5-seed LIME stability
check are in `experiments/explanation_eval.csv`, `explanation_seed_check.csv` and
`explanation_eval.json` (`python src/explanation_eval.py`).
