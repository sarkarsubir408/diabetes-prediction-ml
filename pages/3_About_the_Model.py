"""About the Model page: verified seven-stage learning journey."""

import streamlit as st

from ui_components import (
    inject_theme,
    render_disclaimer_banner,
    render_footer,
    render_header,
    render_hero,
    render_html,
)


def main() -> None:
    st.set_page_config(
        page_title="About the Model — Diabetes Prediction ML Lab",
        page_icon="📘",
        layout="wide",
    )
    inject_theme()
    render_header("about", "KNN · k = 13 · Milestone A")
    render_disclaimer_banner(
        "Educational Learning Journey — Non-Clinical Scope",
        "This documentation summarizes the verified machine-learning implementation in this "
        "repository for educational study only. It is not a medical diagnostic tool, screening "
        "service, or source of healthcare advice.",
    )
    render_hero(
        "About the Model: From Features to Decision Thresholds",
        "Seven verified stages describing how the repository prepares tabular features, "
        "trains a K-Nearest Neighbors pipeline, evaluates trade-offs, and handles local data.",
    )

    render_html(
        """
        <section aria-label="Seven-stage ML learning journey" class="ml-stage-grid">
          <article class="ml-stage-card">
            <div class="ml-stage-head">
              <div class="ml-stage-badge navy">01</div>
              <div>
                <div class="ml-stage-kicker">Stage 1</div>
                <div class="ml-stage-title">Dataset Structure</div>
              </div>
            </div>
            <p class="ml-stage-body">
              Expects a local Pima-style CSV (<span class="ml-stage-code">diabetes.csv</span>,
              excluded from Git) with eight numeric features: Pregnancies, Glucose, BloodPressure,
              SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, and Age, plus binary
              <span class="ml-stage-code">Outcome</span> (0 or 1). Milestone A verified a
              768-row source file by SHA-256.
            </p>
          </article>

          <article class="ml-stage-card">
            <div class="ml-stage-head">
              <div class="ml-stage-badge teal">02</div>
              <div>
                <div class="ml-stage-kicker">Stage 2</div>
                <div class="ml-stage-title">Preprocessing &amp; Scaling</div>
              </div>
            </div>
            <p class="ml-stage-body">
              Zero (<span class="ml-stage-code">0</span>) is replaced with missing
              (<span class="ml-stage-code">NaN</span>) for five columns only: Glucose,
              BloodPressure, SkinThickness, Insulin, and BMI. Zero Pregnancies remains valid.
              Inside the pipeline, <span class="ml-stage-code">SimpleImputer(strategy="median")
              </span> fills missing values and <span class="ml-stage-code">StandardScaler</span>
              scales features for Euclidean distance.
            </p>
          </article>

          <article class="ml-stage-card">
            <div class="ml-stage-head">
              <div class="ml-stage-badge navy">03</div>
              <div>
                <div class="ml-stage-kicker">Stage 3</div>
                <div class="ml-stage-title">K-Nearest Neighbors (k = 13)</div>
              </div>
            </div>
            <p class="ml-stage-body">
              <span class="ml-stage-code">train_model.py</span> tunes
              <span class="ml-stage-code">KNeighborsClassifier</span> over k = 1 to 49
              (capped for smaller datasets) via 5-fold stratified CV maximizing recall.
              Milestone A selected k = 13 with uniform weights and default majority voting
              (7 of 13). The fitted KNN stores actual training vectors, not synthetic neighbors.
            </p>
          </article>

          <article class="ml-stage-card">
            <div class="ml-stage-head">
              <div class="ml-stage-badge teal">04</div>
              <div>
                <div class="ml-stage-kicker">Stage 4</div>
                <div class="ml-stage-title">Validation Approach</div>
              </div>
            </div>
            <p class="ml-stage-body">
              Uses a stratified 80/20 split (seed 42): 614 training records (400 class 0,
              214 class 1) and 154 held-out test records. Imputation and scaling are fit inside
              each CV fold. Caveat: the 614 training records were reused both to pick k and to
              sweep cutoffs 0–13, so the selected 5/13 F1 may be optimistic.
            </p>
          </article>

          <article class="ml-stage-card">
            <div class="ml-stage-head">
              <div class="ml-stage-badge navy">05</div>
              <div>
                <div class="ml-stage-kicker">Stage 5</div>
                <div class="ml-stage-title">Evaluation Metrics</div>
              </div>
            </div>
            <p class="ml-stage-body">
              Reports Accuracy, Precision, Recall, F1, and confusion matrices. On 614 OOF
              validation rows, 7/13 gives 65.2% F1 (TN 347, FP 53, FN 85, TP 129) and 5/13 gives
              67.7% F1 (TN 282, FP 118, FN 44, TP 170). On the separate 154-row historical test
              split, default F1 is 56.0% (TN 82, FP 18, FN 26, TP 28).
            </p>
          </article>

          <article class="ml-stage-card">
            <div class="ml-stage-head">
              <div class="ml-stage-badge teal">06</div>
              <div>
                <div class="ml-stage-kicker">Stage 6</div>
                <div class="ml-stage-title">Model Limitations</div>
              </div>
            </div>
            <p class="ml-stage-body">
              Not clinically validated or externally tested. A single split cannot establish
              generalization to other populations. Source metadata, dates, and participant IDs
              are unavailable, leaving provenance and label timing uncertain. Glucose may partly
              encode the outcome. Values outside training ranges (e.g., age &lt; 21) can be
              unreliable, and KNN probabilities are not automatically calibrated.
            </p>
          </article>
        </section>
        """
    )

    render_html(
        """
        <div class="ml-card-soft" role="region" aria-label="Stage 7 local execution and privacy">
          <div class="ml-stage-head" style="margin-bottom:0.65rem;">
            <div class="ml-stage-badge navy">07</div>
            <div>
              <div class="ml-stage-kicker">Stage 7 · Local Execution &amp; Data Handling</div>
              <div class="ml-stage-title">What the Code Actually Verifies About Data</div>
            </div>
          </div>
          <p class="ml-stage-body">
            The FastAPI service (<span class="ml-stage-code">api.py</span>) does not persist
            request bodies or log submitted feature values; invalid inputs return a sanitized
            HTTP 422. The Streamlit app (<span class="ml-stage-code">app.py</span>) runs local
            in-memory inference via <span class="ml-stage-code">model_bundle.py</span> without
            writing form inputs to disk (usage stats are disabled when launched via
            <span class="ml-stage-code">verify_local.py</span> or with
            <span class="ml-stage-code">.streamlit/config.toml</span>).
            <strong>Important:</strong> the fitted <span class="ml-stage-code">diabetes_model.joblib
            </span> artifact stores training vectors and must remain private alongside
            <span class="ml-stage-code">diabetes.csv</span>. Only load trusted local joblib files.
            Enter fictional example inputs only — never real patient data.
          </p>
        </div>
        """
    )

    with st.expander("Earlier comparative context (from README.md, not rerun here)"):
        st.write(
            "A 7 December 2026 study reported in README.md compared KNN and logistic regression "
            "using 5 repeats of nested five-fold CV on all 768 records (including historical test "
            "records) with default class decisions: full-feature mean fold F1 was 61.74% (KNN) "
            "vs. 62.95% (logistic regression); without glucose it was 50.96% vs. 49.14%. "
            "This Milestone A frontend does not rerun that comparison."
        )

    cta_col, _ = st.columns([1, 3])
    with cta_col:
        try:
            st.page_link("app.py", label="Return to Model Demo", width="stretch")
        except st.errors.StreamlitAPIException:
            st.caption("Use the top navigation bar to return to Model Demo.")

    render_footer()


if __name__ == "__main__":
    main()
