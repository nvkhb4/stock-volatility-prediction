"""Shared fixtures. Run from the repo root:   python -m pytest"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifacts import load_all  # noqa: E402

PROC, EXP, ART = ROOT / "data" / "processed", ROOT / "experiments", ROOT / "artifacts"


@pytest.fixture(scope="session")
def bundle():
    return load_all()


@pytest.fixture(scope="session")
def feats(bundle):
    return bundle["features"]


@pytest.fixture(scope="session")
def schema(bundle):
    return bundle["schema"]


@pytest.fixture(scope="session")
def data():
    d = pd.read_parquet(PROC / "modelling_features.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


@pytest.fixture(scope="session")
def target_meta():
    return json.loads((PROC / "target_meta.json").read_text())


@pytest.fixture(scope="session")
def model_results():
    return json.loads((EXP / "model_results.json").read_text())


@pytest.fixture(scope="session")
def test_rows(data):
    return data[data["split"] == "test"]


@pytest.fixture(scope="session")
def median_values(schema):
    return {f: schema["features"][f]["train_median"] for f in schema["feature_order"]}
