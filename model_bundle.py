"""Shared, validated loading of the locally trained model bundle.

Security note: joblib/pickle artifacts can execute code while loading.
Only load bundles you created yourself or obtained from a source you
fully trust; validation here checks structure, not provenance.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from train_model import FEATURES, ZERO_AS_MISSING

logger = logging.getLogger(__name__)


class ModelBundleError(Exception):
    """Raised when a model bundle is missing, corrupt, or incompatible."""


def validate_bundle(bundle: object) -> dict:
    """Return ``bundle`` if it matches the expected schema, else raise."""
    if not isinstance(bundle, dict):
        raise ModelBundleError("Model bundle is not a dictionary.")
    if bundle.get("features") != FEATURES:
        raise ModelBundleError(
            "Model feature metadata does not match the application feature order."
        )
    if not callable(getattr(bundle.get("model"), "predict", None)):
        raise ModelBundleError("Model bundle does not contain a prediction model.")
    metadata = bundle.get("metadata") or {}
    trained_with = metadata.get("scikit_learn_version")
    if trained_with and trained_with != sklearn.__version__:
        logger.warning(
            "Model bundle was trained with scikit-learn %s; running %s. "
            "Retrain the model to avoid version-mismatch behaviour.",
            trained_with,
            sklearn.__version__,
        )
    return bundle


def load_bundle(path: Path) -> dict:
    """Load and validate a trusted local bundle, raising ModelBundleError."""
    if not Path(path).is_file():
        raise ModelBundleError("Model artifact is missing.")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # corrupt/truncated/wrong-type artifacts
        raise ModelBundleError("Model artifact is invalid or unreadable.") from exc
    return validate_bundle(bundle)


def predict_class(bundle: dict, values: dict) -> int:
    """Predict from a feature-name -> value mapping (order-safe)."""
    validate_bundle(bundle)
    row = pd.DataFrame([{name: values[name] for name in FEATURES}], columns=FEATURES)
    row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)
    predicted = int(bundle["model"].predict(row)[0])
    if predicted not in (0, 1):
        raise ModelBundleError(f"Model returned unexpected class {predicted!r}.")
    return predicted
