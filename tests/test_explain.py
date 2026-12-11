"""SHAP reconstruction, LIME behaviour and the agreement metrics."""
import numpy as np
import pytest

from src.explain import agreement, explain_row

N_ROWS = 12                      # fixed rows; LIME takes about 0.4 s each


@pytest.fixture(scope="module")
def sample(test_rows):
    return test_rows.sample(N_ROWS, random_state=42)


@pytest.fixture(scope="module")
def results(bundle, feats, sample):
    return [explain_row(bundle, {f: float(r[f]) for f in feats}) for _, r in sample.iterrows()]


# ------------------------------------------------------------------ SHAP
def test_shap_reconstruction_matches_the_model_output(results):
    """baseline + sum of SHAP values must equal the predicted probability."""
    for r in results:
        assert r["shap_abs_error"] < 1e-4
        assert np.isclose(r["shap_baseline"] + r["shap_values"].sum(), r["p_high"], atol=1e-4)


def test_shap_is_on_the_probability_scale(results, bundle):
    for r in results:
        assert 0.0 <= r["p_high"] <= 1.0
        assert np.isclose(r["p_high"] + r["p_calm"], 1.0)
        assert 0.0 <= r["shap_baseline"] <= 1.0
        assert np.abs(r["shap_values"]).max() < 1.0               # log-odds values could exceed this
        assert r["scale"] == "probability of high volatility"
    assert results[0]["shap_baseline"] == bundle["shap_baseline"]


def test_verdict_uses_the_frozen_cutoff(results, bundle):
    for r in results:
        assert r["flagged_high"] == (r["p_high"] >= bundle["cutoff"])


# ------------------------------------------------------------------ LIME
def test_lime_returns_a_weight_per_original_feature_and_valid_diagnostics(results, feats):
    for r in results:
        assert len(r["lime_weights"]) == len(feats) == 19
        assert np.isfinite(r["lime_weights"]).all()
        assert -1.0 <= r["lime_r2"] <= 1.0
        assert 0.0 <= r["blackbox_prediction"] <= 1.0
        assert np.isfinite(r["lime_prediction"])
        assert r["blackbox_prediction"] == r["p_high"]            # both methods explain the same output


def test_lime_is_repeatable_with_a_fixed_seed(bundle, feats, test_rows):
    values = {f: float(test_rows.iloc[3][f]) for f in feats}
    a, b = explain_row(bundle, values), explain_row(bundle, values)
    assert np.array_equal(a["lime_weights"], b["lime_weights"]) and a["lime_r2"] == b["lime_r2"]


def test_a_different_seed_changes_the_sampling_only_slightly(bundle, feats, test_rows):
    values = {f: float(test_rows.iloc[3][f]) for f in feats}
    a, b = explain_row(bundle, values, lime_seed=0), explain_row(bundle, values, lime_seed=1)
    assert not np.array_equal(a["lime_weights"], b["lime_weights"])
    assert np.abs(a["lime_weights"] - b["lime_weights"]).max() < 0.05


def test_explanation_matches_the_notebook_result(bundle, feats, test_rows):
    """Notebook 05 reported P(high)=0.666, LIME R^2=0.641, top-3 overlap 1.0 for CEPB on 2026-04-06."""
    row = test_rows[(test_rows["symbol"] == "CEPB") & (test_rows["date"] == "2026-04-06")].iloc[0]
    r = explain_row(bundle, {f: float(row[f]) for f in feats})
    assert round(r["p_high"], 3) == 0.666
    assert round(r["lime_r2"], 3) == 0.641
    assert r["agreement"]["overlap"] == 1.0


# ------------------------------------------------------------------ agreement metric
NAMES = [f"f{i}" for i in range(6)]


def test_identical_rankings_agree_fully():
    v = np.array([0.5, -0.4, 0.3, 0.02, -0.01, 0.0])
    a = agreement(v, v * 2, NAMES)
    assert a["overlap"] == 1.0 and a["sign_agreement"] == 1.0 and a["shared"] == ["f0", "f1", "f2"]


def test_disjoint_top3_has_zero_overlap_and_no_direction():
    shap_v = np.array([0.5, 0.4, 0.3, 0.0, 0.0, 0.0])
    lime_w = np.array([0.0, 0.0, 0.0, 0.5, 0.4, 0.3])
    a = agreement(shap_v, lime_w, NAMES)
    assert a["overlap"] == 0.0 and a["n_shared"] == 0
    assert a["sign_agreement"] is None                            # "n/a": nothing shared


def test_partial_overlap_is_counted_out_of_three():
    shap_v = np.array([0.5, 0.4, 0.3, 0.0, 0.0, 0.0])
    lime_w = np.array([0.5, 0.4, 0.0, 0.3, 0.0, 0.0])
    a = agreement(shap_v, lime_w, NAMES)
    assert a["overlap"] == pytest.approx(2 / 3) and a["shared"] == ["f0", "f1"]


def test_direction_is_compared_only_among_shared_features():
    shap_v = np.array([0.5, -0.4, 0.3, 0.0, 0.0, 0.0])
    lime_w = np.array([0.5, 0.4, 0.0, 0.3, 0.0, 0.0])            # f1 has the opposite sign
    a = agreement(shap_v, lime_w, NAMES)
    assert a["sign_agreement"] == 0.5 and a["sign_by_feature"] == {"f0": True, "f1": False}


def test_ranking_uses_absolute_importance():
    shap_v = np.array([-0.9, 0.1, 0.1, 0.0, 0.0, 0.0])
    lime_w = np.array([0.9, 0.1, 0.1, 0.0, 0.0, 0.0])
    assert agreement(shap_v, lime_w, NAMES)["top_shap"][0] == "f0"
    assert agreement(shap_v, lime_w, NAMES)["sign_by_feature"]["f0"] is False
