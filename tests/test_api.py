"""API tests use a synthetic model fixture and never call an external service."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import api
from train_model import FEATURES, ZERO_AS_MISSING


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "diabetes_model.joblib")
    api.load_model_bundle.cache_clear()
    yield TestClient(api.app)
    api.load_model_bundle.cache_clear()


def synthetic_model_bundle():
    """Fit the same preprocessing/model shape on invented, non-patient rows."""
    rows = pd.DataFrame(
        [
            [0, 80, 60, 10, 20, 18.0, 0.2, 20],
            [5, 200, 100, 30, 250, 45.0, 1.2, 60],
            [1, 100, 65, 15, 50, 22.0, 0.3, 30],
            [6, 180, 90, 25, 200, 40.0, 1.0, 55],
        ],
        columns=FEATURES,
    )
    labels = np.array([0, 1, 0, 1])
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=1)),
        ]
    ).fit(rows, labels)
    return {"model": model, "features": FEATURES}


def valid_payload():
    return {
        "pregnancies": 5,
        "glucose": 200,
        "blood_pressure": 100,
        "skin_thickness": 30,
        "insulin": 250,
        "bmi": 45.0,
        "diabetes_pedigree_function": 1.2,
        "age": 60,
    }


def test_health_reports_liveness_and_model_availability(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_available": False}


def test_predict_loads_model_and_returns_dataset_class(client):
    bundle = synthetic_model_bundle()
    joblib.dump(bundle, api.MODEL_PATH)
    payload = valid_payload()
    feature_row = pd.DataFrame(
        [{feature_name: payload[field] for field, feature_name in api.FEATURE_FIELDS.items()}],
        columns=FEATURES,
    )
    pipeline_result = int(bundle["model"].predict(feature_row)[0])

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["predicted_class"] == pipeline_result == 1
    assert "not a diagnosis" in response.json()["disclaimer"]
    assert client.get("/health").json()["model_available"] is True


def test_predict_converts_zero_measurement_placeholders_to_missing(client, monkeypatch):
    class InspectingModel:
        def predict(self, row):
            assert row[ZERO_AS_MISSING].isna().all().all()
            assert row.loc[0, "Pregnancies"] == 0
            return np.array([1])

    payload = valid_payload() | {
        "pregnancies": 0,
        "glucose": 0,
        "blood_pressure": 0,
        "skin_thickness": 0,
        "insulin": 0,
        "bmi": 0.0,
    }
    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(
            api,
            "load_model_bundle",
            lambda: {"model": InspectingModel(), "features": FEATURES},
        )
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["predicted_class"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"glucose": 301},
        {"age": 0},
        {"pregnancies": -1},
        {"unexpected": 1},
    ],
)
def test_predict_rejects_out_of_range_and_extra_input(client, changes):
    payload = valid_payload() | changes

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "301" not in response.text


def test_predict_reports_missing_model_as_service_unavailable(client):
    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 503
    assert "trained model is unavailable" in response.json()["detail"]


def test_predict_rejects_corrupt_model_bundle(client):
    api.MODEL_PATH.write_bytes(b"not a model")

    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 503
    assert response.json()["detail"].startswith("The trained model is unavailable")


def test_predict_sanitizes_inference_errors_and_does_not_log_features(client, caplog, monkeypatch):
    class BrokenModel:
        def predict(self, _row):
            raise ValueError("failure included a sensitive input")

    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(
            api,
            "load_model_bundle",
            lambda: {"model": BrokenModel(), "features": FEATURES},
        )
        response = client.post("/predict", json=valid_payload())

    assert response.status_code == 500
    assert response.json() == {"detail": "Model inference failed."}
    assert "sensitive input" not in caplog.text


def test_openapi_documents_routes_and_educational_scope(client):
    schema = client.get("/openapi.json").json()
    predict_responses = schema["paths"]["/predict"]["post"]["responses"]

    assert "/health" in schema["paths"]
    assert "/predict" in schema["paths"]
    assert "not a medical" in schema["info"]["description"]
    assert predict_responses["422"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ErrorResponse"
    )


@pytest.mark.parametrize(
    "changes",
    [{"glucose": True}, {"glucose": "200"}, {"bmi": "45.0"}, {"bmi": False}],
)
def test_predict_rejects_booleans_and_numeric_strings(client, changes):
    response = client.post("/predict", json=valid_payload() | changes)
    assert response.status_code == 422


def test_health_reports_corrupt_model_as_unavailable(client):
    api.MODEL_PATH.write_bytes(b"not a model")
    assert client.get("/health").json() == {"status": "ok", "model_available": False}


def test_replaced_model_artifact_is_reloaded_without_restart(client):
    api.MODEL_PATH.write_bytes(b"not a model")
    assert client.post("/predict", json=valid_payload()).status_code == 503
    joblib.dump(synthetic_model_bundle(), api.MODEL_PATH)
    assert client.post("/predict", json=valid_payload()).status_code == 200


def test_predict_rejects_bundle_with_wrong_feature_order(client):
    bundle = synthetic_model_bundle()
    bundle["features"] = list(reversed(FEATURES))
    joblib.dump(bundle, api.MODEL_PATH)
    assert client.post("/predict", json=valid_payload()).status_code == 503
    assert client.get("/health").json()["model_available"] is False
