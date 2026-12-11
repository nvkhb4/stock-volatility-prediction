"""Load the saved model and explainer artifacts for inference.

Nothing here trains anything. The app and the tests call `load_all()` once.
"""
import json
from pathlib import Path

import dill
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

MODEL_FILE = "xgboost.json"
BACKGROUND_FILE = "shap_background.parquet"
LIME_FILE = "lime_explainer.dill"
SCHEMA_FILE = "feature_schema.json"
METADATA_FILE = "metadata.json"
SAMPLE_FILE = "sample_rows.parquet"


def build_shap_explainer(model, background: pd.DataFrame):
    """TreeExplainer, interventional, on the PROBABILITY scale.

    The masker's max_samples is set explicitly: SHAP otherwise cuts a background
    larger than 100 rows down to 100 without saying so.
    """
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.TreeExplainer(
        model, data=masker, feature_perturbation="interventional", model_output="probability"
    )


def load_all(art_dir: Path = ART) -> dict:
    """Return everything the app needs, read from `artifacts/`."""
    art_dir = Path(art_dir)
    meta = json.loads((art_dir / METADATA_FILE).read_text())
    schema = json.loads((art_dir / SCHEMA_FILE).read_text())
    feats = schema["feature_order"]

    model = xgb.XGBClassifier()
    model.load_model(art_dir / MODEL_FILE)

    background = pd.read_parquet(art_dir / BACKGROUND_FILE)[feats]
    shap_explainer = build_shap_explainer(model, background)

    with open(art_dir / LIME_FILE, "rb") as fh:
        lime_explainer = dill.load(fh)

    return {
        "model": model,
        "features": feats,
        "schema": schema,
        "metadata": meta,
        "cutoff": meta["cutoff"],
        "label_threshold": meta["label_threshold"],
        "background": background,
        "shap_explainer": shap_explainer,
        "shap_baseline": float(np.ravel(shap_explainer.expected_value)[0]),
        "lime_explainer": lime_explainer,
    }


def load_samples(art_dir: Path = ART) -> pd.DataFrame:
    """Bundled computed-feature rows (no prices) used to pre-fill the app."""
    return pd.read_parquet(Path(art_dir) / SAMPLE_FILE)
