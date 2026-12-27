"""Validate trusted local joblib artifacts. Deserialization itself can execute code."""

import math
import re
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from numbers import Integral, Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from train_model import FEATURES, ZERO_AS_MISSING


class ModelBundleError(Exception):
    """The local model is unavailable or violates the inference contract."""


def age_warning(age: int) -> str:
    """A data coverage warning, never a clinical cutoff or decision rule."""
    if 21 <= age <= 81:
        return ""
    return (
        "This example is outside the historical training age range of 21 to 81 years. "
        "The predicted class may be unreliable."
    )


def validate_bundle(bundle: object) -> dict:
    if not isinstance(bundle, dict):
        raise ModelBundleError("Expected a model dictionary.")
    features = bundle.get("features")
    if not isinstance(features, list) or features != FEATURES:
        raise ModelBundleError("Incorrect feature order.")
    model = bundle.get("model")
    if not callable(getattr(model, "predict", None)):
        raise ModelBundleError("Missing predictor.")
    if isinstance(model, Pipeline):
        try:
            check_is_fitted(model)
        except (TypeError, ValueError) as exc:
            raise ModelBundleError("Pipeline is not fitted.") from exc

    if list(getattr(model, "feature_names_in_", FEATURES)) != FEATURES or (
        getattr(model, "n_features_in_", len(FEATURES)) != len(FEATURES)
    ):
        raise ModelBundleError("Estimator disagrees with the feature schema.")
    classes = np.asarray(getattr(model, "classes_", [0, 1]))
    if classes.dtype.kind not in "iu" or classes.tolist() != [0, 1]:
        raise ModelBundleError("Expected classes 0 and 1.")

    # Bundles predating the metadata field remain usable if structurally valid.
    info = bundle.get("metadata", {})
    required = {"scikit_learn_version", "dataset_rows", "best_k", "trained_at_utc"}
    if not isinstance(info, dict) or ("metadata" in bundle and not required <= info.keys()):
        raise ModelBundleError("Invalid model metadata.")
    if info.get("scikit_learn_version", sklearn.__version__) != sklearn.__version__:
        raise ModelBundleError("Incompatible scikit-learn version.")
    for name in ("dataset_rows", "best_k"):
        if name in info and (type(info[name]) is not int or info[name] < 1):
            raise ModelBundleError("Invalid training counts.")
    if "dataset_sha256" in info and (
        not isinstance(info["dataset_sha256"], str)
        or not re.fullmatch("[0-9a-f]{64}", info["dataset_sha256"])
    ):
        raise ModelBundleError("Invalid source checksum.")
    if "trained_at_utc" in info:
        try:
            stamp = datetime.fromisoformat(info["trained_at_utc"])
            if stamp.utcoffset() is None or stamp.utcoffset().total_seconds() != 0:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ModelBundleError("Invalid UTC training date.") from exc
    if "best_k" in info and "dataset_rows" in info and info["best_k"] > info["dataset_rows"]:
        raise ModelBundleError("Invalid neighbor count.")
    if isinstance(model, Pipeline):
        knn = model[-1]
        k = getattr(knn, "n_neighbors", None)
        fitted = getattr(knn, "n_samples_fit_", 0)
        if (
            not isinstance(knn, KNeighborsClassifier)
            or type(k) is not int
            or not 1 <= k <= fitted
            or k != info.get("best_k", k)
        ):
            raise ModelBundleError("Inconsistent KNN configuration.")
        # train_test_split rounds the 20% test size up to the next whole row.
        if info and fitted != info["dataset_rows"] - math.ceil(0.2 * info["dataset_rows"]):
            raise ModelBundleError("Training size disagrees with the recorded split.")
    return bundle


@lru_cache(maxsize=1)
def _decode(content: bytes) -> dict:
    # Exact bytes detect replacements even with the same size and modification time.
    return validate_bundle(joblib.load(BytesIO(content)))


def clear_cache():
    _decode.cache_clear()


def load_bundle(path: Path) -> dict:
    """Read the local file on each use. Only deserialization is cached."""
    try:
        return _decode(Path(path).read_bytes())
    except ModelBundleError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize file and deserialization failures
        raise ModelBundleError("Missing or invalid model artifact.") from exc


def predict_class(bundle: dict, values: dict) -> int:
    validate_bundle(bundle)
    if not isinstance(values, dict) or set(values) != set(FEATURES):
        raise ValueError("Expected exactly the eight named features.")
    for name, value in values.items():
        kind = Real if name in ("BMI", "DiabetesPedigreeFunction") else Integral
        if isinstance(value, bool) or not isinstance(value, kind):
            raise ValueError("Unexpected numeric type.")
        if value < 0 or value > np.finfo(float).max or not math.isfinite(value):
            raise ValueError("Expected finite nonnegative values.")
    row = pd.DataFrame([values], columns=FEATURES)
    row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)
    out = np.asarray(bundle["model"].predict(row))
    if out.shape != (1,) or out.dtype.kind not in "iu" or out[0] not in (0, 1):
        raise ModelBundleError("Expected one binary integer class.")
    return int(out[0])
