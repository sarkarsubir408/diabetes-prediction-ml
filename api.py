"""FastAPI endpoints for the educational diabetes-classification demo."""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import JSONResponse

from train_model import FEATURES, ZERO_AS_MISSING

logger = logging.getLogger(__name__)
MODEL_PATH = Path(
    os.environ.get(
        "DIABETES_MODEL_PATH",
        Path(__file__).resolve().parent / "diabetes_model.joblib",
    )
)

FEATURE_FIELDS = {
    "pregnancies": "Pregnancies",
    "glucose": "Glucose",
    "blood_pressure": "BloodPressure",
    "skin_thickness": "SkinThickness",
    "insulin": "Insulin",
    "bmi": "BMI",
    "diabetes_pedigree_function": "DiabetesPedigreeFunction",
    "age": "Age",
}

EDUCATIONAL_DISCLAIMER = (
    "Educational output only; not a diagnosis, clinical risk estimate, or basis "
    "for healthcare decisions."
)


class PredictionRequest(BaseModel):
    """One synthetic or otherwise non-sensitive example in the app's input ranges."""

    model_config = ConfigDict(extra="forbid")

    pregnancies: int = Field(ge=0, le=20)
    glucose: int = Field(ge=0, le=300)
    blood_pressure: int = Field(ge=0, le=200)
    skin_thickness: int = Field(ge=0, le=100)
    insulin: int = Field(ge=0, le=900)
    bmi: float = Field(ge=0, le=70)
    diabetes_pedigree_function: float = Field(ge=0, le=3)
    age: int = Field(ge=1, le=120)


class PredictionResponse(BaseModel):
    predicted_class: int = Field(description="Class label learned from the training dataset.")
    disclaimer: str = EDUCATIONAL_DISCLAIMER


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_available: bool


class ModelUnavailableError(Exception):
    """Raised when a usable local model bundle is unavailable."""


@lru_cache(maxsize=1)
def load_model_bundle() -> dict:
    """Load only the locally generated model bundle with the expected schema."""
    if not MODEL_PATH.is_file():
        raise ModelUnavailableError("Model artifact is missing.")

    try:
        bundle = joblib.load(MODEL_PATH)
        if not isinstance(bundle, dict):
            raise ValueError("Unexpected model bundle format.")
        if bundle.get("features") != FEATURES:
            raise ValueError("Model feature metadata does not match the application.")
        if not callable(getattr(bundle.get("model"), "predict", None)):
            raise ValueError("Model bundle does not contain a prediction model.")
        return bundle
    except Exception as exc:
        logger.error("Model artifact unavailable; failure_type=%s", type(exc).__name__)
        raise ModelUnavailableError("Model artifact is invalid or unreadable.") from None


app = FastAPI(
    title="Diabetes Classification Educational API",
    version="0.1.0",
    description=(
        "A local educational API around the repository's existing scikit-learn pipeline. "
        "It is not a medical diagnostic or clinical risk service. Use synthetic examples only."
    ),
)


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a 422 without echoing submitted values into response or logs."""
    logger.info("Request validation failed; error_count=%s", len(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": "Request validation failed."})


@app.get("/health", response_model=HealthResponse, summary="Check API availability")
def health_check() -> HealthResponse:
    """Report API liveness separately from local model-artifact availability."""
    return HealthResponse(model_available=MODEL_PATH.is_file())


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Classify one educational example",
    description=(
        "Accepts the same bounded feature ranges as the Streamlit demo. "
        "Do not send real patient information. The returned class is not a diagnosis."
    ),
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Invalid request; submitted values are not returned.",
        },
        500: {"model": ErrorResponse, "description": "Model inference failed."},
        503: {"model": ErrorResponse, "description": "The trained model is unavailable."},
    },
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Return the model's dataset class without logging submitted feature values."""
    try:
        bundle = load_model_bundle()
    except ModelUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="The trained model is unavailable. Train the model locally before inference.",
        ) from None

    values = {
        column: getattr(request, field)
        for field, column in FEATURE_FIELDS.items()
    }
    row = pd.DataFrame([values], columns=bundle["features"])
    row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)
    try:
        predicted_class = int(bundle["model"].predict(row)[0])
    except Exception as exc:
        # Exception messages may include request data; log only the error class.
        logger.error("Model inference failed; failure_type=%s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Model inference failed.") from None

    logger.info("Educational prediction completed.")
    return PredictionResponse(predicted_class=predicted_class)
