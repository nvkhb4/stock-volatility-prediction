"""Build the deployment artifacts from the frozen modelling data and the trained model.

Run from the repo root:   python src/build_artifacts.py

Reads   data/processed/*, artifacts/xgboost.json, experiments/model_results.json
Writes  artifacts/shap_background.parquet   200 fixed training rows (SHAP background)
        artifacts/lime_explainer.dill       fitted LIME explainer
        artifacts/feature_schema.json       order, labels, ranges and hard limits for validation
        artifacts/sample_rows.parquet       computed features of test rows, to pre-fill the app
        artifacts/metadata.json             versions, hashes, cutoff, threshold, metrics

No model is trained here. The model file itself comes from notebooks/04_modelling.ipynb.
"""
import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import dill
import lime
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts import (  # noqa: E402
    ART, BACKGROUND_FILE, LIME_DATA_FILE, LIME_FILE, METADATA_FILE, MODEL_FILE, ROOT,
    SAMPLE_FILE, SCHEMA_FILE, build_lime_explainer, build_shap_explainer, load_all,
)

PROC, EXP = ROOT / "data" / "processed", ROOT / "experiments"
MODEL_NAME = "xgboost"          # manual choice, see notebooks/05_explanations.ipynb
BACKGROUND_ROWS, BACKGROUND_SEED = 200, 42
LIME_SEED, LIME_SAMPLES = 0, 5000

# label, group, plain-language description, hard lower/upper limit (None = unbounded)
FEATURE_INFO = {
    "rv_5":           ("Volatility, 5 days",        "Own volatility", "Standard deviation of daily log returns over the last 5 trading days.", 0, None),
    "rv_21":          ("Volatility, 21 days",       "Own volatility", "Same, over the last 21 trading days (about a month).", 0, None),
    "rv_63":          ("Volatility, 63 days",       "Own volatility", "Same, over the last 63 trading days (about a quarter).", 0, None),
    "rv_ratio":       ("Short vs long volatility",  "Own volatility", "5-day volatility divided by 63-day volatility. Above 1 means it is heating up.", 0, None),
    "parkinson_21":   ("High-low volatility, 21 days", "Own volatility", "Volatility estimated from each day's high-low range over 21 days.", 0, None),
    "semidev_21":     ("Downside volatility, 21 days", "Own volatility", "Volatility of the negative daily returns only, over 21 days.", 0, None),
    "ret_5":          ("Return, 5 days",            "Returns", "Log return over the last 5 trading days.", None, None),
    "ret_21":         ("Return, 21 days",           "Returns", "Log return over the last 21 trading days.", None, None),
    "ret_63":         ("Return, 63 days",           "Returns", "Log return over the last 63 trading days.", None, None),
    "maxabs_21":      ("Largest daily move, 21 days", "Returns", "Largest absolute daily log return in the last 21 days.", 0, None),
    "dist_126_high":  ("Distance from 126-day high", "Trend", "Close divided by the 126-day high, minus 1. 0 means at the high.", -1, 0),
    "close_vs_50":    ("Close vs 50-day average",   "Trend", "Close divided by its 50-day average, minus 1.", -1, None),
    "logmed_tv_21":   ("Log median traded value, 21 days", "Liquidity", "Natural log of the median daily traded value (PKR) over 21 days.", None, None),
    "vol_5_63":       ("Volume, 5 vs 63 days",      "Liquidity", "Average volume over 5 days divided by the average over 63 days.", 0, None),
    "mkt_rv_21":      ("Market volatility, 21 days", "Market", "Volatility of the equal-weighted market return over 21 days.", 0, None),
    "mkt_ret_21":     ("Market return, 21 days",    "Market", "Log return of the equal-weighted market over 21 days.", None, None),
    "share_above_50": ("Share of stocks above 50-day average", "Market", "Fraction of stocks closing above their own 50-day average (0 to 1).", 0, 1),
    "usdpkr_chg_21":  ("USD/PKR change, 21 days",   "Macro", "Change in the dollar rate over 21 days, lagged one day.", -1, None),
    "brent_rv_21":    ("Brent volatility, 21 days", "Macro", "Volatility of Brent crude daily returns over 21 days, lagged one day.", 0, None),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main():
    data = pd.read_parquet(PROC / "modelling_features.parquet")
    feats = json.loads((PROC / "feature_list.json").read_text())["features"]
    target = json.loads((PROC / "target_meta.json").read_text())
    results = json.loads((EXP / "model_results.json").read_text())
    missing = set(feats) - set(FEATURE_INFO)
    assert not missing, f"no schema entry for features: {sorted(missing)}"

    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]

    # 1. SHAP background: the same 200 rows the notebook used (fixed seed)
    background = train[feats].sample(BACKGROUND_ROWS, random_state=BACKGROUND_SEED)
    background.to_parquet(ART / BACKGROUND_FILE, index=False)

    # 2. LIME explainer, fitted on the training rows
    lime_explainer = build_lime_explainer(train, feats, seed=LIME_SEED)
    with open(ART / LIME_FILE, "wb") as fh:
        dill.dump(lime_explainer, fh)
    # the same training rows, so the explainer can be rebuilt on any Python version
    train[feats].to_parquet(ART / LIME_DATA_FILE, index=False)

    # 3. Feature schema for input validation and pre-filling
    p1, p99, med = train[feats].quantile(0.01), train[feats].quantile(0.99), train[feats].median()
    schema = {
        "feature_order": feats,
        "groups": list(dict.fromkeys(FEATURE_INFO[f][1] for f in feats)),
        "features": {
            f: {
                "label": FEATURE_INFO[f][0], "group": FEATURE_INFO[f][1],
                "description": FEATURE_INFO[f][2],
                "hard_min": FEATURE_INFO[f][3], "hard_max": FEATURE_INFO[f][4],
                "train_p1": float(p1[f]), "train_p99": float(p99[f]),
                "train_median": float(med[f]),
                "train_min": float(train[f].min()), "train_max": float(train[f].max()),
            }
            for f in feats
        },
    }
    (ART / SCHEMA_FILE).write_text(json.dumps(schema, indent=2))

    # 4. Computed features of the test rows (no price levels), to pre-fill the app
    sample = test[["symbol", "date", "y_high"] + feats].copy()
    sample["date"] = pd.to_datetime(sample["date"]).dt.date
    sample.sort_values(["symbol", "date"]).to_parquet(ART / SAMPLE_FILE, index=False)

    # 5. Metadata
    rep = results[MODEL_NAME]["test_report"]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL_NAME,
        "model_file": MODEL_FILE,
        "model_params": results[MODEL_NAME]["best_params"],
        "output_scale": "probability of high volatility (predict_proba, class 1)",
        "cutoff": results[MODEL_NAME]["cutoff"],
        "cutoff_rule": "maximises F1 on the validation split; frozen",
        "label_threshold": target["threshold_train_p67"],
        "label_rule": "high volatility = forward 21-day realised volatility above the training 67th percentile",
        "data": {
            "source_commit": target["source_commit"],
            "prices_as_of": "2026-11-30",
            "modelling_features_sha256": sha256(PROC / "modelling_features.parquet"),
            "rows": int(len(data)), "train_rows": int(len(train)), "test_rows": int(len(test)),
        },
        "shap": {"explainer": "TreeExplainer", "feature_perturbation": "interventional",
                 "model_output": "probability", "background_rows": BACKGROUND_ROWS,
                 "background_seed": BACKGROUND_SEED},
        "lime": {"mode": "classification", "discretize_continuous": True, "num_samples": LIME_SAMPLES,
                 "num_features": len(feats), "default_seed": LIME_SEED,
                 "training_data_file": LIME_DATA_FILE},
        "test_metrics": {k: rep[k] for k in ("roc_auc", "pr_auc", "brier", "base_rate")},
        "git_commit": git_commit(),
        "versions": {"python": platform.python_version(),
                     **{pkg: md.version(pkg) for pkg in
                        ("xgboost", "shap", "lime", "dill", "scikit-learn", "pandas", "numpy")}},
    }
    (ART / METADATA_FILE).write_text(json.dumps(metadata, indent=2))

    # 6. Check that what we saved loads and behaves
    bundle = load_all()
    proba = bundle["model"].predict_proba(test[feats])[:, 1]
    from sklearn.metrics import average_precision_score
    pr = average_precision_score(test["y_high"], proba)
    assert abs(pr - rep["pr_auc"]) < 1e-3, (pr, rep["pr_auc"])
    one = test.iloc[[0]]
    sv = np.asarray(bundle["shap_explainer"].shap_values(one[feats]))
    recon = bundle["shap_baseline"] + sv.sum()
    assert abs(recon - bundle["model"].predict_proba(one[feats])[0, 1]) < 1e-4
    exp = bundle["lime_explainer"].explain_instance(
        one[feats].to_numpy(dtype=float)[0], bundle["model"].predict_proba, labels=(1,),
        num_features=len(feats), num_samples=500)
    assert len(exp.as_map()[1]) == len(feats)
    print("artifacts written and verified:")
    for f in (MODEL_FILE, BACKGROUND_FILE, LIME_FILE, LIME_DATA_FILE, SCHEMA_FILE, SAMPLE_FILE, METADATA_FILE):
        print(f"  {f:<26}{(ART / f).stat().st_size / 1024:>9.1f} KB")
    print(f"test PR-AUC from the loaded model: {pr:.4f} | SHAP baseline: {bundle['shap_baseline']:.4f}")


if __name__ == "__main__":
    main()
