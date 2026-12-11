"""Black-box vs interpretable trade-off, and within-stock AUC, on the held-out test rows.

Run from the repo root:   python src/tradeoff_analysis.py

Reads   data/processed/*, artifacts/*.joblib, artifacts/xgboost.json, experiments/model_results.json
Writes  experiments/tradeoff_results.json
Trains nothing. Every model's test predictions are regenerated from the saved artifacts and
checked against the PR-AUC saved by notebooks/04_modelling.ipynb before anything is computed.

1. PAIRED date-block bootstrap of the gain of XGBoost over each other model. Both models are
   scored on the SAME resampled blocks of dates, so the interval is for the difference
   (separate intervals for each model would be wider and could not show the gain).
2. Within-stock AUC: how well each model separates a single stock's high-volatility days
   from its calm days, which is what "timing" means. A model that only knows which stocks are
   usually volatile scores well on ordinary AUC but around 0.5 here.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROC, EXP, ART = ROOT / "data" / "processed", ROOT / "experiments", ROOT / "artifacts"

N_BOOT, BLOCK, SEED = 1000, 5, 42            # same block design as notebook 04
MIN_ROWS, MIN_EACH_CLASS = 20, 5             # a stock needs enough rows of both classes
HAR_FEATS = ["rv_5", "rv_21", "rv_63"]
MODELS = ["xgboost", "random_forest", "logistic_regression", "har_rv", "naive"]


def signed_log1p(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = np.sign(df[c]) * np.log1p(np.abs(df[c]))
    return df


def test_scores(test, feats):
    """Score every model on the test rows from the saved artifacts."""
    scores = {}
    m = xgb.XGBClassifier()
    m.load_model(ART / "xgboost.json")
    scores["xgboost"] = m.predict_proba(test[feats])[:, 1]
    scores["random_forest"] = joblib.load(ART / "random_forest.joblib").predict_proba(test[feats])[:, 1]
    lr = joblib.load(ART / "logistic_regression.joblib")
    X = lr["scaler"].transform(signed_log1p(test[lr["feats"]], lr["log_feats"]))
    scores["logistic_regression"] = lr["model"].predict_proba(X)[:, 1]
    har = joblib.load(ART / "har_rv.joblib")
    X = har["scaler"].transform(signed_log1p(test[HAR_FEATS], HAR_FEATS))
    scores["har_rv"] = har["model"].predict_proba(X)[:, 1]
    scores["naive"] = test["rv_21"].to_numpy()              # persistence: today's volatility
    return scores


def metrics(y, s):
    return average_precision_score(y, s), roc_auc_score(y, s)


def paired_bootstrap(test, scores):
    """Resample blocks of consecutive sampled dates; score every model on the same rows."""
    rng = np.random.default_rng(SEED)
    dates = np.sort(test["date"].unique())
    blocks = [dates[i:i + BLOCK] for i in range(0, len(dates), BLOCK)]
    y, date_arr = test["y_high"].to_numpy(), test["date"].to_numpy()
    draws = {m: {"pr": [], "roc": []} for m in MODELS}
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(blocks), size=len(blocks))
        mask = np.isin(date_arr, np.concatenate([blocks[i] for i in pick]))
        if not 0 < y[mask].sum() < mask.sum():
            continue
        for m in MODELS:
            pr, roc = metrics(y[mask], scores[m][mask])
            draws[m]["pr"].append(pr)
            draws[m]["roc"].append(roc)
    out = {}
    for other in MODELS[1:]:
        entry = {}
        for key, name in (("pr", "pr_auc"), ("roc", "roc_auc")):
            d = np.array(draws["xgboost"][key]) - np.array(draws[other][key])
            entry[name] = {"mean_gain": float(d.mean()), "ci_lo": float(np.percentile(d, 2.5)),
                           "ci_hi": float(np.percentile(d, 97.5)),
                           "share_resamples_xgboost_better": float((d > 0).mean())}
        out[other] = entry
    return out, len(draws["xgboost"]["pr"])


def within_stock_auc(test, scores, train):
    y = test["y_high"].to_numpy()
    sym = test["symbol"].to_numpy()
    eligible = []
    for s in np.unique(sym):
        yy = y[sym == s]
        if len(yy) >= MIN_ROWS and min(yy.sum(), len(yy) - yy.sum()) >= MIN_EACH_CLASS:
            eligible.append(s)

    # "identity only" benchmark: each stock's high-volatility rate in the TRAINING years
    train_rate = train.groupby("symbol")["y_high"].mean()
    scores = {**scores, "stock_identity_only": test["symbol"].map(train_rate).fillna(train["y_high"].mean()).to_numpy()}

    per_stock = {m: {} for m in scores}
    for s in eligible:
        idx = sym == s
        for m, sc in scores.items():
            per_stock[m][s] = roc_auc_score(y[idx], sc[idx])
    rows = {}
    weights = np.array([(sym == s).sum() for s in eligible], dtype=float)
    for m in scores:
        v = np.array([per_stock[m][s] for s in eligible])
        rows[m] = {"overall_auc": float(roc_auc_score(y, scores[m])),
                   "within_stock_mean": float(v.mean()), "within_stock_median": float(np.median(v)),
                   "within_stock_row_weighted": float((v * weights).sum() / weights.sum())}

    # paired comparison with the naive rule across stocks, with a stock-level bootstrap interval
    rng = np.random.default_rng(SEED)
    gain = {}
    for other in MODELS[1:]:
        d = np.array([per_stock["xgboost"][s] - per_stock[other][s] for s in eligible])
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
        gain[other] = {"mean_gain": float(d.mean()), "ci_lo": float(np.percentile(boots, 2.5)),
                       "ci_hi": float(np.percentile(boots, 97.5)),
                       "share_stocks_xgboost_better": float((d > 0).mean())}
    return {"n_stocks": len(eligible), "n_rows": int(weights.sum()), "models": rows,
            "xgboost_gain_by_stock": gain}


def main():
    data = pd.read_parquet(PROC / "modelling_features.parquet")
    data["date"] = pd.to_datetime(data["date"])
    feats = json.loads((PROC / "feature_list.json").read_text())["features"]
    saved = json.loads((EXP / "model_results.json").read_text())
    train, test = data[data["split"] == "train"], data[data["split"] == "test"].reset_index(drop=True)

    scores = test_scores(test, feats)
    y = test["y_high"].to_numpy()
    point = {}
    for m in MODELS:
        pr, roc = metrics(y, scores[m])
        assert abs(pr - saved[m]["test_report"]["pr_auc"]) < 1e-3, (m, pr)   # same predictions as notebook 04
        point[m] = {"pr_auc": float(pr), "roc_auc": float(roc)}

    boot, n_ok = paired_bootstrap(test, scores)
    within = within_stock_auc(test, scores, train)
    result = {"test_rows": int(len(test)), "test_base_rate": float(y.mean()),
              "bootstrap": {"resamples": n_ok, "block_dates": BLOCK, "seed": SEED},
              "point_estimates": point, "xgboost_gain_paired": boot, "within_stock": within}
    (EXP / "tradeoff_results.json").write_text(json.dumps(result, indent=2))

    print(f"test rows {len(test):,} | base rate {y.mean():.3f} | {n_ok} paired block-bootstrap resamples\n")
    print("Test metrics, regenerated from the saved artifacts (match notebook 04):")
    print(pd.DataFrame(point).T.round(4).to_string())
    print("\nGain of XGBoost over each model (paired, 95% interval):")
    for other, e in boot.items():
        a, r = e["pr_auc"], e["roc_auc"]
        print(f"  vs {other:<20} PR-AUC {a['mean_gain']:+.4f} [{a['ci_lo']:+.4f}, {a['ci_hi']:+.4f}] "
              f"(better in {a['share_resamples_xgboost_better']:.0%})   "
              f"ROC-AUC {r['mean_gain']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    print(f"\nWithin-stock AUC on {within['n_stocks']} test stocks ({within['n_rows']:,} rows with >= {MIN_ROWS} rows "
          f"and >= {MIN_EACH_CLASS} of each class):")
    print(pd.DataFrame(within["models"]).T.round(4).to_string())
    print("\nXGBoost minus other model, mean within-stock AUC (stock-level bootstrap 95% interval):")
    for other, g in within["xgboost_gain_by_stock"].items():
        print(f"  vs {other:<20} {g['mean_gain']:+.4f} [{g['ci_lo']:+.4f}, {g['ci_hi']:+.4f}] "
              f"(XGBoost better on {g['share_stocks_xgboost_better']:.0%} of stocks)")


if __name__ == "__main__":
    main()
