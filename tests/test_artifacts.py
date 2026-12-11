"""The saved artifacts load, are mutually consistent, and are not stale."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from conftest import ART, PROC
from src.artifacts import load_samples

PRICE_COLS = {"open", "high", "low", "close", "volume", "adj_close", "adj_vol"}


def test_artifacts_load_without_training(bundle):
    for key in ("model", "shap_explainer", "lime_explainer", "background", "schema", "metadata"):
        assert bundle[key] is not None
    assert bundle["metadata"]["model"] == "xgboost"
    assert hasattr(bundle["model"], "predict_proba")


def test_feature_order_is_the_same_everywhere(bundle, feats):
    booster_names = bundle["model"].get_booster().feature_names
    assert booster_names is None or list(booster_names) == feats
    assert list(bundle["lime_explainer"].feature_names) == feats
    assert list(bundle["background"].columns) == feats
    assert len(feats) == bundle["model"].n_features_in_ == 19


def test_cutoff_and_threshold_match_their_sources(bundle, model_results, target_meta):
    assert bundle["cutoff"] == model_results["xgboost"]["cutoff"]
    assert 0 < bundle["cutoff"] < 1
    assert bundle["label_threshold"] == target_meta["threshold_train_p67"]


def test_artifacts_are_not_stale_against_the_data(bundle):
    """metadata.json records the hash of the table the artifacts were built from."""
    h = hashlib.sha256((PROC / "modelling_features.parquet").read_bytes()).hexdigest()
    assert bundle["metadata"]["data"]["modelling_features_sha256"] == h, \
        "data changed since the artifacts were built: run python src/build_artifacts.py"


def test_loaded_model_reproduces_the_saved_test_result(bundle, feats, test_rows, model_results):
    proba = bundle["model"].predict_proba(test_rows[feats])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    pr_auc = average_precision_score(test_rows["y_high"], proba)
    assert abs(pr_auc - model_results["xgboost"]["test_report"]["pr_auc"]) < 1e-3


def test_shap_background_is_200_fixed_training_rows(bundle, feats, data):
    bg = bundle["background"]
    assert len(bg) == 200 and not bg.isna().any().any()
    train = data[data["split"] == "train"]
    expected = train[feats].sample(200, random_state=42)
    assert np.allclose(bg.to_numpy(), expected.to_numpy())             # same seed -> same rows
    assert 0 < bundle["shap_baseline"] < 1


def test_sample_rows_have_features_but_no_prices(feats, test_rows):
    s = load_samples()
    assert len(s) == len(test_rows)
    assert {"symbol", "date", "y_high", *feats} <= set(s.columns)
    assert not PRICE_COLS & set(s.columns)                             # PSX prices must not be redistributed
    assert not PRICE_COLS & set(pd.read_parquet(ART / "shap_background.parquet").columns)


def test_metadata_records_what_is_needed_to_reproduce(bundle):
    m = bundle["metadata"]
    for key in ("created_utc", "model_params", "cutoff", "label_threshold", "data", "shap", "lime",
                "test_metrics", "versions", "output_scale"):
        assert key in m, key
    assert m["data"]["source_commit"] == "47af5f91761f02c05bb205c72a9401336722a730"
    assert {"xgboost", "shap", "lime", "dill", "scikit-learn"} <= set(m["versions"])
    assert m["shap"]["background_rows"] == 200 and m["lime"]["num_samples"] == 5000


# ------------------------------------------------------------------ LIME works on any Python version
def test_lime_source_is_reported(bundle):
    assert bundle["lime_source"] in ("saved pickle", "rebuilt from training data")


def test_lime_training_data_is_features_only():
    lt = pd.read_parquet(ART / "lime_training_data.parquet")
    assert not PRICE_COLS & set(lt.columns)
    assert not lt.isna().any().any() and len(lt) > 20_000


def test_rebuilt_lime_explainer_matches_the_saved_one(bundle, feats, test_rows):
    """The fallback must give the same explanation as the pickle, not just 'some' explanation."""
    from src.artifacts import build_lime_explainer
    from src.explain import explain_row

    values = {f: float(test_rows.iloc[7][f]) for f in feats}
    saved = explain_row(bundle, values)
    rebuilt_bundle = {**bundle, "lime_explainer": build_lime_explainer(pd.read_parquet(ART / "lime_training_data.parquet"), feats)}
    rebuilt = explain_row(rebuilt_bundle, values)
    assert np.allclose(saved["lime_weights"], rebuilt["lime_weights"])
    assert saved["lime_r2"] == pytest.approx(rebuilt["lime_r2"])


def test_loader_falls_back_when_the_saved_pickle_is_unusable(monkeypatch):
    """Simulates the Python-version failure seen on Streamlit Cloud (the pickle loads but crashes)."""
    import dill

    from src.artifacts import load_all

    class Broken:
        def explain_instance(self, *a, **k):
            raise TypeError("'NoneType' object is not callable")

    monkeypatch.setattr(dill, "load", lambda fh: Broken())
    with pytest.warns(UserWarning, match="rebuilding"):
        b = load_all()
    assert b["lime_source"] == "rebuilt from training data"
    assert len(b["lime_explainer"].feature_names) == 19
