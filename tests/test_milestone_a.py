"""Regression tests for the local educational checkpoint. No private files needed."""

import os
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
import model_bundle as mb
import threshold_explorer as explorer
import train_model as train

VALUES = dict.fromkeys(train.FEATURES, 1)


class Predictor:
    def __init__(self, result=1):
        self.result = result

    def predict(self, X):
        return [self.result]


def bundle(result=1):
    return {"features": train.FEATURES.copy(), "model": Predictor(result)}


@pytest.mark.parametrize("wrong", [False, "1", 0.9, 1.2, np.nan, [1], -1, 2])
def test_output_must_be_one_binary_integer(wrong):
    with pytest.raises(mb.ModelBundleError):
        mb.predict_class(bundle(wrong), VALUES)


@pytest.mark.parametrize("bad", [False, "1", np.inf, np.nan, -1, None, 1.5])
def test_shared_input_rejects_invalid_integer_fields(bad):
    with pytest.raises(ValueError):
        mb.predict_class(bundle(), VALUES | {"Age": bad})


@pytest.mark.parametrize(
    "info",
    [
        None,
        [],
        "other",
        {"scikit_learn_version": "0.0"},
        {"best_k": True},
        {"dataset_rows": 0},
        {"dataset_sha256": "oops"},
        {"trained_at_utc": "yesterday"},
    ],
)
def test_malformed_or_incompatible_metadata(info):
    with pytest.raises(mb.ModelBundleError):
        mb.validate_bundle(bundle() | {"metadata": info})


def test_cross_check_estimator_against_envelope():
    b = bundle()
    b["model"].feature_names_in_ = np.array(train.FEATURES[::-1])
    with pytest.raises(mb.ModelBundleError):
        mb.validate_bundle(b)
    b = bundle()
    b["model"].classes_ = np.array([1, 2])
    with pytest.raises(mb.ModelBundleError):
        mb.validate_bundle(b)


def test_readiness_replacement_and_deletion(monkeypatch, tmp_path):
    path = tmp_path / "local.joblib"
    monkeypatch.setattr(api, "MODEL_PATH", path)
    client = TestClient(api.app)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    joblib.dump(bundle(1), path)
    stamp = path.stat()
    assert client.get("/ready").status_code == 200
    assert mb.predict_class(api.load_model_bundle(), VALUES) == 1
    joblib.dump(bundle(0), path)
    assert path.stat().st_size == stamp.st_size
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert mb.predict_class(api.load_model_bundle(), VALUES) == 0
    joblib.dump(bundle(2), path)
    assert client.get("/ready").status_code == 503
    path.unlink()
    assert client.get("/health").json()["model_available"] is False
    assert client.get("/ready").status_code == 503


def test_small_folds_cannot_request_too_many_neighbors():
    X = pd.DataFrame(np.ones((24, 8)), columns=train.FEATURES)
    splits, grid = train.training_folds(X, pd.Series([0, 1] * 12))
    assert len(splits) == 5
    assert grid == list(range(1, 20))
    with pytest.raises(ValueError, match="class"):
        train.training_folds(X, pd.Series([0] * 20 + [1] * 4))
    with pytest.raises(ValueError, match="missing"):
        train.training_folds(X.assign(BMI=np.nan), pd.Series([0, 1] * 12))


def test_full_training_grid_remains_unchanged():
    X = pd.DataFrame(np.ones((614, 8)), columns=train.FEATURES)
    _, grid = train.training_folds(X, pd.Series([0] * 400 + [1] * 214))
    assert grid == list(range(1, 50))


def test_replayed_cutoffs_and_provenance():
    d = explorer.load_results()
    assert [r["fp"] for r in d["rows"]] == [
        400,
        311,
        247,
        194,
        156,
        118,
        78,
        53,
        34,
        18,
        9,
        4,
        0,
        0,
    ]
    assert [r["fn"] for r in d["rows"]] == [
        0,
        4,
        10,
        17,
        28,
        44,
        71,
        85,
        118,
        138,
        164,
        195,
        208,
        212,
    ]
    for key in ("checkpoint", "dataset_sha256"):
        broken = deepcopy(d)
        broken[key] = "incorrect"
        with pytest.raises(ValueError):
            explorer.validate_results(broken)


def test_local_explorer_without_model(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DIABETES_MODEL_PATH", str(tmp_path / "absent.joblib"))
    root = Path(__file__).resolve().parents[1]
    page = AppTest.from_file(str(root / "pages/2_KNN_Decision_Threshold.py"))
    page.run(timeout=25)
    assert not page.exception and page.warning
    assert [m.value for m in page.metric] == ["77.5%", "70.9%", "60.3%", "65.2%", "85", "53"]
    page.slider[0].set_value(5).run()
    assert [m.value for m in page.metric] == ["73.6%", "59.0%", "79.4%", "67.7%", "44", "118"]
    assert page.dataframe[0].value.to_numpy().tolist() == [[282, 118], [44, 170]]
