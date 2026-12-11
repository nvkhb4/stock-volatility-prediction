"""Input validation for the app (errors block the model, warnings only inform)."""
import math

import pytest

from src.explain import validate_inputs


def test_typical_values_pass_cleanly(median_values, schema):
    assert validate_inputs(median_values, schema) == ([], [])


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), float("-inf"), "abc", True])
def test_unusable_values_are_errors(bad, median_values, schema):
    values = {**median_values, "rv_21": bad}
    errors, _ = validate_inputs(values, schema)
    assert len(errors) == 1 and "Volatility, 21 days" in errors[0]


def test_missing_feature_is_an_error(median_values, schema):
    values = dict(median_values)
    del values["rv_5"]
    errors, _ = validate_inputs(values, schema)
    assert any("Volatility, 5 days" in e and "required" in e for e in errors)


def test_numeric_strings_are_accepted(median_values, schema):
    values = {**median_values, "rv_21": "0.02"}
    assert validate_inputs(values, schema)[0] == []


def test_every_hard_limit_is_enforced(schema, median_values):
    checked = 0
    for f, info in schema["features"].items():
        if info["hard_min"] is not None:
            errors, _ = validate_inputs({**median_values, f: info["hard_min"] - 0.01}, schema)
            assert any(info["label"] in e for e in errors), f
            assert not validate_inputs({**median_values, f: max(info["hard_min"], info["train_median"])}, schema)[0]
            checked += 1
        if info["hard_max"] is not None:
            errors, _ = validate_inputs({**median_values, f: info["hard_max"] + 0.01}, schema)
            assert any(info["label"] in e for e in errors), f
            checked += 1
    assert checked >= 15


def test_specific_domain_limits(schema, median_values):
    f = schema["features"]
    assert f["rv_21"]["hard_min"] == 0                                     # volatility cannot be negative
    assert (f["share_above_50"]["hard_min"], f["share_above_50"]["hard_max"]) == (0, 1)
    assert f["dist_126_high"]["hard_max"] == 0                             # cannot be above the 126-day high
    assert f["close_vs_50"]["hard_min"] == -1                              # a price cannot fall below zero


def test_unusual_value_warns_but_is_not_an_error(schema, median_values):
    info = schema["features"]["rv_21"]
    unusual = (info["train_p99"] + info["train_max"]) / 2                  # beyond p99, inside the training range
    errors, warns = validate_inputs({**median_values, "rv_21": unusual}, schema)
    assert errors == [] and len(warns) == 1 and "1st-99th percentile" in warns[0]


def test_value_outside_the_training_range_warns_about_extrapolation(schema, median_values):
    info = schema["features"]["rv_21"]
    errors, warns = validate_inputs({**median_values, "rv_21": info["train_max"] * 2}, schema)
    assert errors == [] and len(warns) == 1 and "extrapolating" in warns[0]


def test_hard_limits_hold_for_all_real_training_data(data, schema):
    """The limits must never reject a genuine observation."""
    for f, info in schema["features"].items():
        if info["hard_min"] is not None:
            assert data[f].min() >= info["hard_min"], f
        if info["hard_max"] is not None:
            assert data[f].max() <= info["hard_max"], f


def test_schema_ranges_are_consistent(schema):
    for f, info in schema["features"].items():
        assert info["train_min"] <= info["train_p1"] <= info["train_median"] <= info["train_p99"] <= info["train_max"], f
        assert all(math.isfinite(info[k]) for k in ("train_min", "train_p1", "train_median", "train_p99", "train_max"))
        assert info["label"] and info["description"] and info["group"] in schema["groups"]
