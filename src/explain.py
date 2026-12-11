"""Input validation and the SHAP + LIME computation for one observation.

Shared by the Streamlit app and the tests, so both run exactly the same code.
Everything is on ONE scale: the probability of high volatility (predict_proba, class 1).
"""
import threading

import numpy as np
import pandas as pd

K_TOP = 3
LIME_SEED, LIME_SAMPLES = 0, 5000
_LIME_LOCK = threading.Lock()      # the cached LIME explainer holds one shared random state


def validate_inputs(values: dict, schema: dict):
    """Check one observation. Returns (errors, warnings), each a list of readable strings.

    errors   - the value cannot be used (missing, not a number, outside a hard limit)
    warnings - the value is usable but unusual compared with the training data
    """
    errors, warnings = [], []
    for f in schema["feature_order"]:
        info = schema["features"][f]
        label, v = info["label"], values.get(f)
        if v is None or isinstance(v, bool):
            errors.append(f"{label}: a number is required.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{label}: '{v}' is not a number.")
            continue
        if not np.isfinite(v):
            errors.append(f"{label}: must be a finite number.")
            continue
        lo, hi = info["hard_min"], info["hard_max"]
        if lo is not None and v < lo:
            errors.append(f"{label}: must be at least {lo:g} (you entered {v:g}).")
            continue
        if hi is not None and v > hi:
            errors.append(f"{label}: must be at most {hi:g} (you entered {v:g}).")
            continue
        if v < info["train_min"] or v > info["train_max"]:
            warnings.append(
                f"{label} = {v:.4g} is outside everything seen in training "
                f"({info['train_min']:.4g} to {info['train_max']:.4g}); the model is extrapolating.")
        elif v < info["train_p1"] or v > info["train_p99"]:
            warnings.append(
                f"{label} = {v:.4g} is unusual: outside the training 1st-99th percentile "
                f"({info['train_p1']:.4g} to {info['train_p99']:.4g}).")
    return errors, warnings


def agreement(shap_vals, lime_w, feats, k=K_TOP):
    """Top-k overlap / k (ranking by absolute importance) and sign match among shared features."""
    top_s = list(np.argsort(-np.abs(shap_vals))[:k])
    top_l = list(np.argsort(-np.abs(lime_w))[:k])
    shared = [i for i in top_s if i in top_l]
    sign = (float(np.mean([np.sign(shap_vals[i]) == np.sign(lime_w[i]) for i in shared]))
            if shared else None)                       # None = "n/a": nothing shared
    return {
        "overlap": len(shared) / k, "n_shared": len(shared), "sign_agreement": sign,
        "top_shap": [feats[i] for i in top_s], "top_lime": [feats[i] for i in top_l],
        "shared": [feats[i] for i in shared],
        "sign_by_feature": {feats[i]: bool(np.sign(shap_vals[i]) == np.sign(lime_w[i])) for i in shared},
    }


def explain_row(bundle: dict, values: dict, lime_seed=LIME_SEED, lime_samples=LIME_SAMPLES) -> dict:
    """Prediction, SHAP and LIME for one validated observation."""
    feats, model = bundle["features"], bundle["model"]
    X = pd.DataFrame([[float(values[f]) for f in feats]], columns=feats)

    p_high = float(model.predict_proba(X)[0, 1])

    sv = np.asarray(bundle["shap_explainer"].shap_values(X))[0]
    baseline = bundle["shap_baseline"]
    reconstruction = baseline + float(sv.sum())

    with _LIME_LOCK:
        lime = bundle["lime_explainer"]
        lime.random_state.seed(lime_seed)          # same input -> same explanation every time
        exp = lime.explain_instance(
            X.to_numpy(dtype=float)[0], model.predict_proba, labels=(1,),
            num_features=len(feats), num_samples=lime_samples)
    w = np.zeros(len(feats))
    for idx, weight in exp.as_map()[1]:
        w[idx] = weight

    return {
        "features": feats, "x": X.iloc[0].to_dict(),
        "p_high": p_high, "p_calm": 1.0 - p_high,
        "flagged_high": p_high >= bundle["cutoff"], "cutoff": bundle["cutoff"],
        "shap_values": sv, "shap_baseline": baseline,
        "shap_reconstruction": reconstruction, "shap_abs_error": abs(reconstruction - p_high),
        "lime_weights": w, "lime_r2": float(exp.score),
        "lime_prediction": float(exp.local_pred[0]), "blackbox_prediction": p_high,
        "agreement": agreement(sv, w, feats),
        "scale": "probability of high volatility",
    }
