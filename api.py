"""FastAPI endpoints for the educational diabetes-classification demo."""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictInt
from starlette.responses import JSONResponse

from model_bundle import ModelBundleError, load_bundle, predict_class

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


def _reject_bool_or_string(value: object) -> object:
    if isinstance(value, (bool, str)):
        raise ValueError("Numeric values must be JSON numbers, not booleans/strings.")
    return value


StrictNumber = Annotated[float, BeforeValidator(_reject_bool_or_string)]


class PredictionRequest(BaseModel):
    """One synthetic or otherwise non-sensitive example in the app's input ranges."""

    model_config = ConfigDict(extra="forbid")

    pregnancies: StrictInt = Field(ge=0, le=20)
    glucose: StrictInt = Field(ge=0, le=300)
    blood_pressure: StrictInt = Field(ge=0, le=200)
    skin_thickness: StrictInt = Field(ge=0, le=100)
    insulin: StrictInt = Field(ge=0, le=900)
    bmi: StrictNumber = Field(ge=0, le=70)
    diabetes_pedigree_function: StrictNumber = Field(ge=0, le=3)
    age: StrictInt = Field(ge=1, le=120)


class PredictionResponse(BaseModel):
    predicted_class: Literal[0, 1] = Field(
        description="Class label learned from the training dataset."
    )
    disclaimer: str = EDUCATIONAL_DISCLAIMER


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_available: bool


class ModelUnavailableError(Exception):
    """Raised when a usable local model bundle is unavailable."""


@lru_cache(maxsize=4)
def _load_bundle_cached(path: str, _mtime_ns: int, _size: int) -> dict:
    return load_bundle(Path(path))


def load_model_bundle() -> dict:
    """Load the validated bundle; reloads automatically if the file changes."""
    try:
        stat = MODEL_PATH.stat()
    except OSError:
        raise ModelUnavailableError("Model artifact is missing.") from None
    try:
        return _load_bundle_cached(str(MODEL_PATH), stat.st_mtime_ns, stat.st_size)
    except ModelBundleError as exc:
        logger.error("Model artifact unavailable; failure_type=%s", type(exc).__name__)
        raise ModelUnavailableError("Model artifact is invalid or unreadable.") from None


# Backwards-compatible cache clearing for tests/callers.
load_model_bundle.cache_clear = _load_bundle_cached.cache_clear  # type: ignore[attr-defined]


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
    """Report liveness; model_available is true only for a valid, loadable bundle."""
    try:
        load_model_bundle()
    except ModelUnavailableError:
        return HealthResponse(model_available=False)
    return HealthResponse(model_available=True)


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

    values = {column: getattr(request, field) for field, column in FEATURE_FIELDS.items()}
    try:
        predicted_class = predict_class(bundle, values)
    except Exception as exc:  # noqa: BLE001 - sanitize inference errors
        # Exception messages may include request data; log only the error class.
        logger.error("Model inference failed; failure_type=%s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Model inference failed.") from None

    logger.info("Educational prediction completed.")
    return PredictionResponse(predicted_class=predicted_class)
