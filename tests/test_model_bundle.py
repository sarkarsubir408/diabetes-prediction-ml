"""Regression tests for shared bundle validation (Streamlit + API)."""

import joblib
import numpy as np
import pytest

from model_bundle import ModelBundleError, load_bundle, predict_class, validate_bundle
from train_model import FEATURES


class DummyModel:
    def predict(self, row):
        assert list(row.columns) == FEATURES
        return np.array([1])


def test_validate_bundle_accepts_expected_schema():
    bundle = {"model": DummyModel(), "features": FEATURES}
    assert validate_bundle(bundle) is bundle


@pytest.mark.parametrize(
    "bundle",
    [
        "not-a-dict",
        {"features": FEATURES},
        {"model": DummyModel(), "features": list(reversed(FEATURES))},
        {"model": object(), "features": FEATURES},
    ],
)
def test_validate_bundle_rejects_bad_bundles(bundle):
    with pytest.raises(ModelBundleError):
        validate_bundle(bundle)


def test_load_bundle_rejects_corrupt_and_missing_files(tmp_path):
    with pytest.raises(ModelBundleError):
        load_bundle(tmp_path / "missing.joblib")
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not a pickle")
    with pytest.raises(ModelBundleError):
        load_bundle(corrupt)
    wrong_type = tmp_path / "wrong.joblib"
    joblib.dump([1, 2, 3], wrong_type)
    with pytest.raises(ModelBundleError):
        load_bundle(wrong_type)


def test_predict_class_maps_values_by_name_not_position():
    bundle = {"model": DummyModel(), "features": FEATURES}
    values = {name: 1 for name in reversed(FEATURES)}  # shuffled insertion order
    assert predict_class(bundle, values) == 1
