"""FastAPI endpoints for the educational diabetes-classification demo."""

import logging
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictInt
from starlette.responses import JSONResponse

from model_bundle import ModelBundleError, age_warning, clear_cache, load_bundle, predict_class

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
    "for healthcare decisions. Fictional examples only. Inputs outside the training "
    "population may give unreliable results."
)


def _reject_bool_or_string(value: object) -> object:
    if type(value) not in (int, float):
        raise ValueError("Numeric values must be JSON numbers, not booleans/strings.")
    return value


StrictNumber = Annotated[float, BeforeValidator(_reject_bool_or_string)]


class PredictionRequest(BaseModel):
    """One synthetic or otherwise non-sensitive example in the app's input ranges."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pregnancies: StrictInt = Field(ge=0, le=20)
    glucose: StrictInt = Field(ge=0, le=300)
    blood_pressure: StrictInt = Field(ge=0, le=200)
    skin_thickness: StrictInt = Field(ge=0, le=100)
    insulin: StrictInt = Field(ge=0, le=900)
    bmi: StrictNumber = Field(ge=0, le=70)
    diabetes_pedigree_function: StrictNumber = Field(ge=0, le=3)
    age: StrictInt = Field(
        ge=1,
        le=120,
        description="Input bounds only. The historical training ages were 21 to 81 years.",
    )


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


def load_model_bundle() -> dict:
    try:
        return load_bundle(MODEL_PATH)
    except ModelBundleError:
        raise ModelUnavailableError("Model unavailable.") from None


load_model_bundle.cache_clear = clear_cache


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


@app.get("/ready", responses={503: {"model": ErrorResponse}})
def readiness() -> dict[str, str]:
    """Require a loadable model and a successful fictional prediction."""
    probe = dict(zip(FEATURE_FIELDS.values(), [1, 110, 70, 20, 80, 25.0, 0.47, 30], strict=True))
    try:
        predict_class(load_model_bundle(), probe)
    except Exception:  # noqa: BLE001 - do not expose model internals
        raise HTTPException(status_code=503, detail="Model not ready.") from None
    return {"status": "ready"}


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
    disclaimer = EDUCATIONAL_DISCLAIMER
    if warning := age_warning(request.age):
        disclaimer += " " + warning
    return PredictionResponse(predicted_class=predicted_class, disclaimer=disclaimer)
