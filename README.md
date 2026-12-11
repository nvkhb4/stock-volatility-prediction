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
- **Chosen model:** HAR-RV (logistic regression and XGBoost were also trained
  and compared; see `experiments/final_choice.json`).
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
experiments/              Model comparison results and the final model choice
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

Requires Python 3.13 (artifacts, in particular `artifacts/lime_explainer.dill`,
were built and pickled with this version — see comments in `requirements.txt`).

The app only loads pre-built artifacts from `artifacts/`; it does not train
anything. To rebuild those artifacts from the frozen modelling data and
trained model:

```bash
python src/build_artifacts.py
```

## Model details

See `artifacts/metadata.json` for exact versions, feature-data hashes, the
decision cutoff, and test metrics (ROC-AUC ≈ 0.75, PR-AUC ≈ 0.69 for the
XGBoost artifact used in SHAP/LIME; see `experiments/final_choice.json` for
the cross-model comparison that led to the final HAR-RV choice).
