"""Load the saved model and explainer artifacts for inference.

Nothing here trains anything. The app and the tests call `load_all()` once.
"""
import json
import warnings
from pathlib import Path

import dill
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

MODEL_FILE = "xgboost.json"
BACKGROUND_FILE = "shap_background.parquet"
LIME_FILE = "lime_explainer.dill"
LIME_DATA_FILE = "lime_training_data.parquet"     # training features LIME is fitted on
LIME_SEED = 0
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


def build_lime_explainer(training: pd.DataFrame, feats: list, seed: int = LIME_SEED):
    """LIME explainer fitted on the training rows (tabular, discretised, class 1 = high volatility)."""
    return LimeTabularExplainer(
        training[feats].to_numpy(), feature_names=feats, class_names=["calm", "high"],
        mode="classification", discretize_continuous=True, random_state=seed)


def load_lime(art_dir: Path, feats: list, model, probe_row: pd.DataFrame):
    """Load the saved LIME explainer, or rebuild it from the saved training data.

    A pickled LIME explainer carries small functions that only work on the Python version
    that saved it, so loading can succeed and the first explanation can still crash on
    another version. We therefore run a tiny test explanation, and if anything goes
    wrong we rebuild the same explainer from lime_training_data.parquet. Both give the
    same explanations for the same seed (see tests). Returns (explainer, source).
    """
    try:
        with open(Path(art_dir) / LIME_FILE, "rb") as fh:
            explainer = dill.load(fh)
        explainer.explain_instance(
            probe_row[feats].to_numpy(dtype=float)[0], model.predict_proba, labels=(1,),
            num_features=len(feats), num_samples=100)
        return explainer, "saved pickle"
    except Exception as exc:                                  # noqa: BLE001 - any failure -> rebuild
        warnings.warn(f"Saved LIME explainer unusable here ({type(exc).__name__}); rebuilding it "
                      f"from {LIME_DATA_FILE}.")
        training = pd.read_parquet(Path(art_dir) / LIME_DATA_FILE)
        return build_lime_explainer(training, feats), "rebuilt from training data"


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

    lime_explainer, lime_source = load_lime(art_dir, feats, model, background.iloc[[0]])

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
        "lime_source": lime_source,
    }


def load_samples(art_dir: Path = ART) -> pd.DataFrame:
    """Bundled computed-feature rows (no prices) used to pre-fill the app."""
    return pd.read_parquet(Path(art_dir) / SAMPLE_FILE)
