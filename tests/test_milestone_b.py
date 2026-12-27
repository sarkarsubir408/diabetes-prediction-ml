"""Milestone B regression checks. All rows are invented and only used in tests."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from fastapi.testclient import TestClient
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import api
from model_bundle import ModelBundleError, validate_bundle
from train_model import FEATURES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fitted():
    frame = pd.DataFrame(np.arange(24 * 8).reshape(24, 8), columns=FEATURES)
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    pipe.fit(frame, [0, 1] * 12)
    return {
        "model": pipe,
        "features": FEATURES.copy(),
        "metadata": {
            "scikit_learn_version": sklearn.__version__,
            "trained_at_utc": "2026-01-01T12:00:00+00:00",
            "dataset_rows": 30,
            "best_k": 3,
        },
    }


def test_supported_metadata_and_legacy(fitted):
    assert validate_bundle(fitted) is fitted
    fitted["metadata"]["dataset_sha256"] = "a" * 64
    assert validate_bundle(fitted) is fitted
    del fitted["metadata"]
    assert validate_bundle(fitted) is fitted


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset_rows": 12},
        {"dataset_rows": 100},
        {"best_k": 4},
        {"dataset_sha256": 10**63},
    ],
)
def test_metadata_must_agree_with_training(fitted, changes):
    fitted["metadata"].update(changes)
    with pytest.raises(ModelBundleError):
        validate_bundle(fitted)


def test_partial_metadata_is_not_a_legacy_bundle(fitted):
    del fitted["metadata"]["trained_at_utc"]
    with pytest.raises(ModelBundleError):
        validate_bundle(fitted)


@pytest.mark.parametrize("k", [0, True, 1.5, 25])
def test_legacy_knn_still_needs_a_feasible_integer_k(fitted, k):
    del fitted["metadata"]
    fitted["model"][-1].n_neighbors = k
    with pytest.raises(ModelBundleError):
        validate_bundle(fitted)


def test_api_age_boundaries_do_not_change_the_response_schema(fitted, tmp_path, monkeypatch):
    path = tmp_path / "example.joblib"
    monkeypatch.setattr(api, "MODEL_PATH", path)
    joblib.dump(fitted, path)
    client = TestClient(api.app)
    for age, outside in [(20, True), (21, False), (81, False), (82, True)]:
        payload = dict.fromkeys(api.FEATURE_FIELDS, 1) | {"age": age}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        result = response.json()
        assert set(result) == {"predicted_class", "disclaimer"}
        assert "not a diagnosis" in result["disclaimer"]
        assert ("21 to 81" in result["disclaimer"]) is outside


def test_metadata_failure_is_safe_for_health_readiness_and_inference(fitted, tmp_path, monkeypatch):
    path = tmp_path / "example.joblib"
    monkeypatch.setattr(api, "MODEL_PATH", path)
    fitted["metadata"] = {}
    joblib.dump(fitted, path)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok", "model_available": False}
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json=dict.fromkeys(api.FEATURE_FIELDS, 1)).status_code == 503


def test_api_dependency_and_container_boundaries():
    def pins(filename):
        return {
            line
            for line in (ROOT / filename).read_text().splitlines()
            if line and not line.startswith(("#", "-r "))
        }

    api_pins = pins("requirements-api.txt")
    full = pins("requirements.txt")
    assert api_pins < full and full - api_pins == {
        dep for dep in full if dep.startswith("streamlit==")
    }
    assert all("==" in line for line in full | pins("requirements-dev.txt"))
    docker = (ROOT / "Dockerfile").read_text()
    assert [line for line in docker.splitlines() if line.startswith("COPY ")] == [
        "COPY requirements-api.txt ./",
        "COPY api.py train_model.py model_bundle.py ./",
    ]
    assert "useradd --create-home --uid 10001 appuser" in docker
    assert docker.rsplit("USER ", 1)[1].splitlines()[0] == "appuser"
    assert "127.0.0.1:8000/health" in docker
    for name in [".dockerignore", ".gitignore"]:
        patterns = (ROOT / name).read_text().splitlines()
        assert {"*.csv", "*.joblib", "__pycache__/", "*.py[cod]"} <= set(patterns)
