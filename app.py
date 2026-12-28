"""Streamlit interface for an educational diabetes ML demo."""

import os
import re
from decimal import Decimal
from pathlib import Path

import streamlit as st

from model_bundle import ModelBundleError, age_warning, load_bundle, predict_class
from ui_components import (
    KNN_DIAGRAM_SVG,
    inject_theme,
    render_disclaimer_banner,
    render_footer,
    render_header,
    render_hero,
    render_html,
)

MODEL_PATH = Path(
    os.environ.get(
        "DIABETES_MODEL_PATH", Path(__file__).resolve().with_name("diabetes_model.joblib")
    )
)

DEFAULT_INPUTS = {
    "Pregnancies": 1,
    "Glucose": 110,
    "BloodPressure": 70,
    "SkinThickness": 20,
    "Insulin": 80,
    "BMI": 25.0,
    "DiabetesPedigreeFunction": 0.47,
    "Age": 30,
}

FICTIONAL_PRESETS = {
    "profile_a": {
        "Pregnancies": 1,
        "Glucose": 96,
        "BloodPressure": 68,
        "SkinThickness": 21,
        "Insulin": 84,
        "BMI": 23.8,
        "DiabetesPedigreeFunction": 0.28,
        "Age": 26,
    },
    "profile_b": {
        "Pregnancies": 5,
        "Glucose": 154,
        "BloodPressure": 82,
        "SkinThickness": 32,
        "Insulin": 165,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.72,
        "Age": 47,
    },
}

FIELD_KEYS = {
    "Pregnancies": "demo_pregnancies",
    "Glucose": "demo_glucose",
    "BloodPressure": "demo_blood_pressure",
    "SkinThickness": "demo_skin_thickness",
    "Insulin": "demo_insulin",
    "BMI": "demo_bmi",
    "DiabetesPedigreeFunction": "demo_pedigree",
    "Age": "demo_age",
}


# Keep unsubmitted text intact until validation. Native number inputs can
# silently turn an empty field into zero or truncate fractional counts.
FIELDS = {
    "Pregnancies": ("Pregnancies", 0, 20),
    "Glucose": ("Glucose", 0, 300),
    "BloodPressure": ("Blood pressure", 0, 200),
    "SkinThickness": ("Skin thickness", 0, 100),
    "Insulin": ("Insulin", 0, 900),
    "BMI": ("BMI", 0, 70),
    "DiabetesPedigreeFunction": ("Diabetes pedigree function", 0, 3),
    "Age": ("Age (years)", 1, 120),
}


def _apply_preset(preset_values: dict) -> None:
    for feature, state_key in FIELD_KEYS.items():
        st.session_state[state_key] = str(preset_values[feature])


def _field(feature: str) -> str:
    label, low, high = FIELDS[feature]
    key = FIELD_KEYS[feature]
    st.session_state.setdefault(key, str(DEFAULT_INPUTS[feature]))
    kind = "whole number" if isinstance(DEFAULT_INPUTS[feature], int) else "decimal"
    return st.text_input(label, key=key, help=f"Enter a {kind} from {low} to {high}.")


def _parse_fields(raw: dict[str, str]) -> dict[str, int | float]:
    values = {}
    for feature, (label, low, high) in FIELDS.items():
        text = raw[feature].strip()
        integer = isinstance(DEFAULT_INPUTS[feature], int)
        pattern = r"[0-9]+" if integer else r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
        number = Decimal(text) if re.fullmatch(pattern, text) else None
        if number is None or not low <= number <= high:
            kind = "whole number" if integer else "number"
            raise ValueError(f"{label} requires a {kind} from {low} to {high}.")
        values[feature] = int(number) if integer else float(number)
        if number and not values[feature]:
            raise ValueError(f"{label} is too small to represent. Enter a different value.")
    return values


def _badge_for_bundle(bundle: dict | None) -> str:
    if bundle is None:
        return "Model unavailable"
    meta = bundle.get("metadata", {})
    best_k = meta.get("best_k") if isinstance(meta, dict) else None
    if type(best_k) is int and best_k > 0:
        return f"KNN · k = {best_k}"
    return "KNN · Educational"


def _render_output_card(predicted_class: int | None, *, synthetic: bool) -> None:
    header = (
        '<div class="ml-card-header"><div>'
        '<h2 class="ml-card-title">Model Output (Predicted Class)</h2>'
        '<p class="ml-card-subtitle">Dataset class assignment only, not a diagnosis</p>'
        "</div></div>"
    )

    if predicted_class is None:
        body = (
            '<div class="ml-empty-state">'
            '<div class="ml-empty-title">No example run yet</div>'
            '<p class="ml-empty-text">'
            "Adjust the eight fictional inputs and click "
            "<strong>Run educational example</strong> to see a class label."
            "</p></div>"
        )
    else:
        result_kind = "Synthetic UI fixture" if synthetic else "Predicted dataset class"
        css_class = "cls-1" if predicted_class == 1 else "cls-0"
        pill_class = "ml-pill ml-pill-navy" if predicted_class == 0 else "ml-pill"
        label = (
            "Class 1 (Positive dataset label)"
            if predicted_class == 1
            else "Class 0 (Negative dataset label)"
        )
        body = f"""
        <div class="ml-result-banner {css_class}">
          <div>
            <div class="ml-result-kicker">{result_kind} · Last submitted example</div>
            <div class="ml-result-class">{label}</div>
          </div>
          <span class="{pill_class}">Output: {predicted_class}</span>
        </div>
        <p class="ml-card-subtitle">Run again to apply any edits to the form.</p>
        <div class="ml-unavailable-box">
          <div class="ml-unavailable-row">
            <span>Neighbor vote count</span>
            <span class="ml-unavailable-tag">Unavailable</span>
          </div>
          <p class="ml-card-subtitle">
            The current <code>model_bundle.predict_class</code> interface returns a binary
            class (<code>0</code> or <code>1</code>) only and does not expose neighbor votes.
          </p>
        </div>
        <p class="ml-card-subtitle">
          Class 0 and class 1 refer to labels in the training dataset, not a medical diagnosis.
        </p>
        """

    render_html(f'<div class="ml-card">{header}{body}</div>')


def _render_knn_explainer(k_label: str) -> None:
    render_html(
        f"""
        <div class="ml-card-soft">
          <div class="ml-card-header">
            <div>
              <h2 class="ml-card-title">How K-Nearest Neighbors Works</h2>
              <p class="ml-card-subtitle">Verified against the repository pipeline</p>
            </div>
          </div>
          {KNN_DIAGRAM_SVG}
          <ol class="ml-steps">
            <li>
              <span class="ml-step-num">1.</span>
              <span><strong>Zero handling &amp; imputation:</strong> Zeros in Glucose, Blood
              pressure, Skin thickness, Insulin, and BMI are treated as missing and filled with
              training medians. Zero Pregnancies remains valid.</span>
            </li>
            <li>
              <span class="ml-step-num">2.</span>
              <span><strong>Standardize:</strong> Features are scaled so large units (such as
              insulin) do not outweigh smaller ones (such as pedigree function).</span>
            </li>
            <li>
              <span class="ml-step-num">3.</span>
              <span><strong>Nearest training examples:</strong> The fitted KNN model compares
              distances against stored training vectors ({k_label}) and predicts the binary
              dataset class using the model's default rule.</span>
            </li>
          </ol>
        </div>
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Model Demo — Diabetes Prediction ML Lab",
        page_icon="🩺",
        layout="wide",
    )
    inject_theme()

    try:
        bundle = load_bundle(MODEL_PATH)
    except ModelBundleError:
        bundle = None

    synthetic = bool(bundle and bundle.get("metadata", {}).get("synthetic_ui_fixture") is True)
    badge_text = "Synthetic UI fixture" if synthetic else _badge_for_bundle(bundle)
    render_header("model_demo", badge_text)
    render_disclaimer_banner(
        "Educational ML Demonstration Only — Not a Medical Application",
        "Not for medical use. This model is not clinically validated and cannot diagnose "
        "diabetes, screen patients, or estimate an individual's clinical risk. Do not use "
        "its output to make healthcare decisions. Use fictional inputs only.",
    )
    if synthetic:
        st.warning(
            "Synthetic UI test only. Class labels are simulated. No trained model is in use."
        )
    render_hero(
        "Model Demo: Fictional Example Classification",
        "Use a trusted local model to enable the example form."
        if bundle is None
        else "Choose a fictional profile or enter eight values, then run the example.",
    )

    if bundle is None:
        st.error(
            "Model unavailable. Check the trusted local model and package versions. "
            "The Threshold Explorer and About the Model pages work without a model."
        )
        _render_knn_explainer("k = 13 in Milestone A")
        render_footer()
        return

    meta = bundle.get("metadata", {})
    k_val = meta.get("best_k") if isinstance(meta, dict) else None
    k_label = f"k = {k_val}" if type(k_val) is int and k_val > 0 else "configured k"

    preset_cols = st.columns(3)
    for col, letter in zip(preset_cols, ("A", "B")):
        col.button(
            f"Load fictional Profile {letter}",
            width="stretch",
            on_click=_apply_preset,
            args=(FICTIONAL_PRESETS[f"profile_{letter.lower()}"],),
        )
    # A prediction belongs only to its submit event. A fresh render clears it,
    # including on navigation, preset changes, or an explicit Clear.
    preset_cols[2].button("Clear output", width="stretch")
    prediction = None

    left_col, right_col = st.columns([7, 5], gap="large")

    with left_col:
        with st.form("prediction_form"):
            render_html(
                """
                <div class="ml-card-header">
                  <div>
                    <h2 class="ml-card-title">Fictional Example Feature Inputs</h2>
                    <p class="ml-card-subtitle">
                      Zero means missing for glucose, blood pressure, skin thickness,
                      insulin and BMI.
                    </p>
                  </div>
                  <span class="ml-pill ml-pill-navy">8 Features</span>
                </div>
                """
            )
            raw = {}
            for col, features in zip(st.columns(2), (list(FIELDS)[:4], list(FIELDS)[4:])):
                with col:
                    for feature in features:
                        raw[feature] = _field(feature)

            st.caption(
                "Values outside the training population can give unreliable results. "
                "The historical training ages were 21 to 81 years. "
                "Form limits only check input format and range."
            )
            submitted = st.form_submit_button(
                "Run educational example",
                type="primary",
                width="stretch",
            )

    if submitted:
        try:
            values = _parse_fields(raw)
        except ValueError as exc:
            left_col.error(str(exc))
        else:
            if warning := age_warning(values["Age"]):
                st.warning(warning)
            try:
                prediction = predict_class(bundle, values)
            except Exception:  # noqa: BLE001 - never display internal model errors
                left_col.error("Prediction failed. Check the inputs and trusted local model.")

    with right_col:
        _render_output_card(prediction, synthetic=synthetic)
        if prediction is not None:
            st.info(
                "This demo does not display a clinical risk estimate. "
                "KNN class probabilities are not automatically calibrated."
            )
        _render_knn_explainer(k_label)

    render_footer()


if __name__ == "__main__":
    main()
