"""Target arithmetic, split purging and leakage checks on the frozen modelling table.

Raw prices are not in the repo (they are PSX's data), so these tests work on
data/processed/. The full "delete everything after day t and recompute" feature check
needs prices; notebook 03 runs it, and the structural checks below guard what a repo
clone can verify.
"""
import json

import numpy as np
import pandas as pd

from conftest import PROC

TARGET_COLS = {"rv_fwd_21", "y_high", "target_end"}


# ------------------------------------------------------------------ target arithmetic
def test_label_is_forward_rv_above_frozen_threshold(data, target_meta):
    thr = target_meta["threshold_train_p67"]
    assert ((data["rv_fwd_21"] > thr).astype(int) == data["y_high"]).all()


def test_frozen_threshold_is_the_training_67th_percentile(data, target_meta):
    thr = target_meta["threshold_train_p67"]
    p67_final = data.loc[data["split"] == "train", "rv_fwd_21"].quantile(0.67)
    # notebook 03 documents a tiny known gap: the threshold was fixed before the
    # incomplete-history rows were dropped
    assert abs(thr - p67_final) < 5e-4


def test_forward_rv_is_positive_and_finite(data):
    assert np.isfinite(data["rv_fwd_21"]).all()
    assert (data["rv_fwd_21"] > 0).all()


def test_class_rates_are_workable_in_every_split(data):
    """Plan section 4: warn if a split's high rate leaves the 10%-70% band."""
    rates = data.groupby("split")["y_high"].mean()
    assert rates.between(0.10, 0.70).all(), rates.to_dict()
    assert abs(rates["train"] - 0.33) < 0.03          # frozen on the training 67th percentile


def test_forward_rv_definition_matches_the_notebook_formula():
    """Replica of notebook 03: forward RV = rolling 21-day std shifted back 21 rows
    = std(r[t+1 .. t+21], ddof=1)."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.02, 200))
    via_shift = r.rolling(21, min_periods=21).std().shift(-21)
    for t in (0, 10, 57, 150):
        assert np.isclose(via_shift[t], np.std(r[t + 1:t + 22], ddof=1))
    assert via_shift.iloc[-21:].isna().all()          # the last 21 rows have no full window


# ------------------------------------------------------------------ table integrity
def test_no_missing_values_or_duplicate_keys(data, feats):
    assert not data[feats + ["rv_fwd_21", "y_high"]].isna().any().any()
    assert not data.duplicated(["symbol", "date"]).any()


def test_one_row_per_stock_per_sampled_date_and_at_most_100(data):
    assert data.groupby("date").size().max() <= 100


def test_features_match_feature_list_and_exclude_target_columns(data, feats):
    listed = json.loads((PROC / "feature_list.json").read_text())["features"]
    assert feats == listed and len(feats) == 19
    assert not TARGET_COLS & set(feats)
    assert not {"symbol", "date", "split"} & set(feats)            # no ticker or date inputs
    assert set(feats) <= set(data.columns)


def test_modelling_table_has_no_price_levels(data):
    assert not {"open", "high", "low", "close", "volume", "adj_close"} & set(data.columns)


# ------------------------------------------------------------------ splits and leakage
def test_splits_are_in_time_order_with_a_purge_gap(data):
    span = data.groupby("split")["date"].agg(["min", "max"])
    assert span.loc["train", "max"] < span.loc["val", "min"] < span.loc["val", "max"] < span.loc["test", "min"]
    # rows whose 21-day target window would cross a boundary were dropped, so the last
    # feature date before a boundary sits about 21 trading days (>= 28 calendar days) earlier
    assert (span.loc["val", "min"] - span.loc["train", "max"]).days >= 28
    assert (span.loc["test", "min"] - span.loc["val", "max"]).days >= 28


def test_split_labels_agree_with_the_calendar(data):
    d = data["date"]
    assert d[data["split"] == "train"].between("2017-07-01", "2022-12-31").all()
    assert d[data["split"] == "val"].between("2023-01-01", "2024-06-30").all()
    assert d[data["split"] == "test"].between("2024-07-01", "2026-10-31").all()


def test_no_feature_is_a_copy_of_the_target(data, feats):
    """A feature that tracks the future volatility almost perfectly would signal leakage."""
    corr = data[feats].corrwith(data["rv_fwd_21"], method="spearman").abs()
    assert corr.max() < 0.8, corr.sort_values().tail(3).to_dict()


def test_redundant_feature_pairs_were_pruned(data, feats):
    """Plan section 5: no pair of features with |Spearman rho| > 0.9 on the training rows."""
    c = data.loc[data["split"] == "train", feats].corr(method="spearman").abs().to_numpy().copy()
    np.fill_diagonal(c, 0)
    assert c.max() <= 0.9, c.max()
