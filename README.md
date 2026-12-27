# Diabetes Prediction: KNN Classification Demo

An educational machine learning project that uses Python and scikit-learn to demonstrate diabetes-outcome classification with a K-Nearest Neighbors (KNN) model. It includes the existing Streamlit interface and a small FastAPI REST service for local learning and testing.

The project includes data preprocessing, cross-validation, hyperparameter tuning, model evaluation, automated tests, and a local interactive web interface.

> **Medical disclaimer:** This project is for educational purposes only. It is not clinically validated and must not be used to diagnose diabetes, estimate individual clinical risk, or guide treatment. Model predictions are not a substitute for professional medical assessment.

## Milestone A · KNN decision thresholds

**Explore without the dataset.** After installing the dependencies, run
`python -m streamlit run app.py` and open **KNN Decision Threshold**.
This page uses the saved aggregate validation counts. Only the prediction
form requires a locally trained model.

**Reproduce on Windows.** Clone this repository into a new folder and double-click
`Start.cmd`. The launcher checks for the authorized `diabetes.csv` beside
the script or in Downloads. Set `DIABETES_CSV_PATH` for another location.
A checksum mismatch stops verification before fitting. No data is downloaded.

The launcher uses the Python launcher for Windows with Python 3.11 or 3.12.
It creates a dedicated environment, installs requirements on first use
(internet needed for packages), checks dependencies, runs Ruff and the tests,
and reproduces the model locally when missing. It verifies both the historical
matrix and the 14 validation cutoffs before starting Streamlit on loopback.
Stop with Ctrl+C. The script never overwrites an existing model.
Only use a clean package or a trusted model you created yourself.
Joblib can execute code during loading. The fitted KNN stores training vectors
and must remain private along with the CSV.

**Architecture.** `train_model.py` validates the CSV and fits a median imputer,
standardizer and KNN. `app.py` and `api.py` both call `model_bundle.py`
for input checks, ordered features, zero handling and one binary class.
A small in-memory cache compares file contents on each access, so swapping
or removing the artifact takes effect without a restart. The independent
Streamlit page `pages/2_KNN_Decision_Threshold.py` opens `threshold_explorer.py`
and reads only `threshold_validation_results.json`. Its slider works even
when the model is missing. It cannot change the prediction rule or API.

### What changes when five votes are enough?

All values below come from **614 training records**. Each record contributed
one prediction from a pipeline fitted without its validation fold.

| Minimum positive votes | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 of 13 · prediction default | 77.5% | 70.9% | 60.3% | 65.2% | 347 | 53 | 85 | 129 |
| 5 of 13 · exploratory selection | 73.6% | 59.0% | 79.4% | 67.7% | 282 | 118 | 44 | 170 |

Five votes recovered **41 more recorded positives** at the cost of **65 more
false alarms**. F1 rose by 2.6 percentage points using unrounded values.
The prediction app retains the original majority rule.

- The source is the owner-recovered, 768-row CSV. Its SHA-256 is
  `698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72`.
- Reconstruct the original stratified 80/20 split with seed 42. The 154
  historical test records are excluded from threshold fitting and selection.
  Historical reproduction separately checks the fixed test matrix below.
- `knn_threshold.py` fixes uniform Euclidean KNN at 13 neighbors and uses
  five shuffled stratified folds with seed 42. Each fold learns medians and
  scaling from its own fitting rows. The five zero placeholders are handled
  by the same loader used for baseline training. A cutoff is inclusive.
  Zero predicts all positive and 13 requires unanimity. Undefined precision
  is set to zero. Maximize pooled positive-class F1 over 0–13, favoring
  proximity to seven and then the higher cutoff on ties.
- Selection and reporting reuse the same predictions. The 614 records
  previously informed the choice of k. The selected F1 may be optimistic.
  Neither the validation table nor the historical test is external validation.
  Missing source metadata, dates and participant IDs leave provenance, label
  timing and participant independence uncertain. Glucose could partly encode
  the outcome. No future-risk, screening or treatment inference is supported.

### Earlier comparative evidence

The 7 December 2026 study already compared majority, KNN and logistic
regression using 5 repeats of nested five-fold CV on all 768 records.
The earlier analysis includes historical test records and uses default
class decisions. Its full-feature mean fold F1 was 61.74% for KNN and
62.95% for logistic regression. Without glucose it was 50.96% and 49.14%,
respectively. The ranking depends on the feature set. This checkpoint
reuses those reported results without rerunning that comparison or changing
the baseline. The December aggregate JSON has SHA-256
`f3ad67ae7127da92d1f0a85a3f877ab3e91698f35714a5e22ad26136ce770327`.

### Milestone A verification

The local source checkpoint `0bd35ee` was built on [the historical baseline](https://github.com/sarkarsubir408/diabetes-prediction-ml/commit/8e3814c52618af925e5602c8d2badf4d5fa87caa).
The original trainer reproduced the historical metrics before integration of
the threshold experiment, explorer and eight associated tests.

| Check | Observed result |
|---|---|
| Original suite | 31 passed on Linux Python 3.11 |
| Original plus both threshold suites | 39 passed |
| Linux suite | 68/68 passed on Python 3.11.18 and 3.12.16 |
| Windows suite (owner-reported) | 68/68 passed |
| Windows Streamlit (owner-reported) | A fictional input returned class 0. At 5/13 votes the explorer displayed 73.6% accuracy, 79.4% recall and 67.7% F1. |
| Real CSV replay | Historical matrix and all 14 saved validation matrices matched on both Python versions |
| Dependency checks and Ruff | Passed locally |
| Chromium 143 | Form submission, warnings, navigation, 7, 5, 8, 9, 13 and 0 votes, return to default and unchanged prediction |
| Loopback FastAPI | Health, readiness, two fictional classifications and sanitized invalid input verified |

The runtime used scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.4.6 and joblib 1.6.0.
SciPy resolved to 1.17.1 on Python 3.11 and 1.18.1 on 3.12. FastAPI emitted
an upstream OpenTelemetry deprecation warning in both test runs.
The Windows results above were reported by the project owner for the source
checkpoint. They cover the tests and specified UI checks. The full Windows
launcher and Docker runtime were not independently verified for Milestone A.
See [GitHub Actions](https://github.com/sarkarsubir408/diabetes-prediction-ml/actions/workflows/ci.yml)
for hosted CI results. CI runs software tests using fictional fixtures.
It does not have access to the private dataset or trained model.

**Correction to the recovered explorer.** At 8 votes the saved false-positive count
was 44 and the replay gave 34. At 9 votes it was 31 and the replay gave 18.
True negatives are therefore 366 and 382, respectively. Both Python versions
and a separate direct Euclidean distance calculation agreed across all 14
cutoffs, with no ties at the 13th neighbor. The default and F1-selected rows
are unchanged. This is a software cross-check on the same records.

![Five-vote validation view captured from the local Streamlit app](docs/threshold-explorer.png)

**Replay and rollback.** In a configured Python environment, `python verify_local.py`
runs the real-data checks. The automated Windows entry point additionally tests
the software and starts the app. For a clean rollback, close the app and use
the preserved prior checkout. To inspect the original source from any Git
clone containing the baseline, use `git worktree add --detach ../diabetes-baseline 8e3814c`
with an unused destination. Keep the dataset, fitted model and virtual environment local.

## Milestone B · Engineering reliability

The combined suite passed **81/81 tests** on Linux with Python 3.11.18 and
3.12.16. The 13 new tests extend the 68 from Milestone A. The Windows
results above apply to Milestone A only.

| Area | Evidence |
|---|---|
| Reproducibility | The original model reproduced the 154-row test matrix and all 14 training-only validation matrices matched on both Python versions. |
| Training | Each class needs five training examples after the split. Each fitting fold needs an observed value per feature. The KNN grid stops at the smaller of 49 and the smallest fitting fold. The reference grid stays at 1–49. |
| Inference | Both interfaces check feature order, input types, finite nonnegative values and one binary integer output. The loader checks required metadata, fitted row count and neighbor count. Trusted legacy bundles without a metadata field retain structural checks. |
| Availability | Liveness stays separate from readiness. A fictional prediction must succeed for readiness. Tests cover replacement with unchanged size and timestamp, deletion, corrupt files and sanitized prediction failures. |
| Interfaces | Local Chromium exercised the prediction form, the age warning and six explorer cutoffs. The API ran with only its own dependencies. Live checks covered health, readiness, fictional predictions, age boundaries and invalid input. |
| Build checks | Ruff and dependency checks passed. The workflow discovers both threshold suites and runs the full suite on Python 3.11 and 3.12. Refer to the linked Actions runs for hosted results. |

**Age and population limits.** The 614 training rows span ages 21 to 81.
Both interfaces warn when a fictional example falls outside that range.
The warning leaves the decision rule unchanged. An age within this range
does not establish that an example belongs to the study population or that
the output is medically meaningful.

**Docker status.** No Docker executable or daemon was available for this
checkpoint. Static regression checks cover the API-only requirements,
explicit copy list, non-root user, health check and exclusions for private
artifacts. The API-only Python environment passed its live checks without
Streamlit. Building and running the current container remains unverified.
The earlier Docker notes below describe a previous revision.

## Historical baseline · 154 held-out records

The results below were reproduced by running the unchanged training script against the recovered 768-record dataset. The dataset and generated model remain local and are excluded from version control.

| Metric | Result |
|---|---:|
| Dataset records | 768 |
| Training records | 614 |
| Test records | 154 |
| Best K value | 13 |
| Best 5-fold cross-validation recall | 60.3% |
| Test accuracy | 71.4% |
| Test precision | 60.9% |
| Test recall | 51.9% |
| Test F1 score | 56.0% |

### Confusion Matrix

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 82 | 18 |
| Actual positive | 26 | 28 |

These results describe one held-out test split, not clinical performance. Recall optimization alone does not establish that the model is suitable for medical use. The dataset and generated model are excluded from the repository, so independent reproduction requires an authorized dataset copy.

### Earlier local validation (2026-11-30)

- The regenerated model reproduced the table above at the displayed precision: best `k=13`, 5-fold CV recall 60.3%, test accuracy 71.4%, precision 60.9%, recall 51.9%, F1 56.0%, and confusion matrix `[[82, 18], [26, 28]]`.
- FastAPI inference and the Streamlit prediction form were previously checked with synthetic inputs against the regenerated model. Their predicted classes matched direct predictions from the same model pipeline. In this validation, the Streamlit page and health endpoint also returned HTTP 200 on loopback; that was a startup smoke check, not a new full browser interaction test.
- The validation found and corrected an inference-preprocessing inconsistency. Training, FastAPI, and Streamlit now convert zero placeholders in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` to missing values before the pipeline imputes them. A zero value for `Pregnancies` remains valid.
- The automated suite passed **14 tests** in the Python 3.11.4 project environment. These tests use synthetic fixtures; they do not establish clinical validity or independently reproduce the model metrics.
- Docker Desktop **4.100.1** with Docker CLI/Engine **29.9.3** built and ran the API image. The `python:3.11-slim` base resolved to `sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34`. The container used Python **3.11.18**, NumPy **2.4.6**, pandas **3.1.1**, scikit-learn **1.9.1**, joblib **1.6.0**, FastAPI **0.165.0**, Pydantic **2.14.4**, Streamlit **1.67.0**, and Uvicorn **0.55.0**; `pip check` reported no broken requirements in either the container or host project environment.
- Container runtime checks passed with three synthetic records: API classes `0, 0, 1` matched direct predictions from the regenerated host model, including an input with zero-as-missing placeholders. The container health check reported healthy; the missing-model case returned HTTP 503 for inference, and an out-of-range input returned a sanitized HTTP 422. The OpenAPI document exposed `/health` and `/predict`.
- The generated model was mounted read-only, the dataset and model were absent from the image, and the published port was bound to `127.0.0.1` only. No live or real-patient data was used.
- Docker emitted a deprecation warning because this build used its legacy builder; Buildx was not installed. The image built successfully, but future Docker versions may remove that builder. The base-image tag and dependency ranges are not fully pinned, so later builds may resolve different versions.

## Skills and Technologies

- **Programming:** Python
- **Data handling:** Pandas, NumPy
- **Machine learning:** scikit-learn, K-Nearest Neighbors (KNN)
- **Preprocessing:** Median imputation, feature standardization
- **Model selection:** GridSearchCV, stratified five-fold cross-validation
- **Evaluation:** Accuracy, precision, recall, F1 score, confusion matrix, classification report
- **Applications:** Streamlit interface, FastAPI REST API, Pydantic validation, OpenAPI docs
- **Containerisation:** Dockerfile for a local API prototype
- **Testing and version control:** pytest, API integration tests, Git, GitHub

## What This Project Demonstrates

- Splitting data into training and test sets before model selection.
- Building a scikit-learn pipeline to combine preprocessing and model training.
- Using median imputation and feature scaling with KNN.
- Tuning the number of neighbors (`k`) using five-fold cross-validation and recall scoring.
- Evaluating a selected model on a held-out test set.
- Saving and loading a trained model pipeline.
- Building a local Streamlit interface for interactive demonstration.
- Writing automated tests for dataset validation and preprocessing assumptions.
- Wrapping the existing model bundle with a validated FastAPI inference endpoint.
- Exercising API validation, model-loading errors, and inference through local synthetic fixtures.
- Building and running the local FastAPI container with the model mounted read-only and the published port restricted to loopback.
- Checking API and Streamlit predictions against direct inference from the regenerated local model using synthetic inputs.

## Dataset

The training script expects a CSV file named `diabetes.csv` in the project directory with these columns:

`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`

The target column, `Outcome`, must contain binary labels: `0` and `1`.

Obtain the dataset from a legitimate source and follow its license and redistribution terms. The dataset is not included in this repository.

For the commonly used Pima-style diabetes dataset, zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are treated as missing-value placeholders. This is a dataset-specific assumption and should be verified against the source documentation. A value of zero for `Pregnancies` is valid and is not treated as missing.

## How the Pipeline Works

1. **Data validation:** Checks the expected dataset columns and target labels.
2. **Train/test split:** Uses a stratified split with a fixed random seed.
3. **Missing-value imputation:** `SimpleImputer(strategy="median")` learns medians from the relevant training data.
4. **Feature scaling:** `StandardScaler` standardizes features using statistics learned from the training data.
5. **Model selection:** `GridSearchCV` compares KNN neighbor counts from 1 through 49 using stratified five-fold cross-validation and recall scoring.
6. **Evaluation:** Reports metrics on the held-out test set after model selection.
7. **Model saving:** Saves the trained model bundle as `diabetes_model.joblib` for the Streamlit app.

Keeping preprocessing inside the pipeline helps ensure that imputation and scaling are fitted separately within each cross-validation training fold.

Recall measures the proportion of actual positive examples identified by the model. Improving recall may increase false positives, so precision and other metrics should also be considered.

## Project Structure

```text
diabetes-prediction-ml/
├── Start.cmd
├── verify_local.py
├── app.py
├── pages/2_KNN_Decision_Threshold.py
├── knn_threshold.py
├── threshold_explorer.py
├── threshold_validation_results.json
├── docs/threshold-explorer.png
├── api.py
├── model_bundle.py
├── train_model.py
├── requirements.txt
├── requirements-api.txt
├── requirements-dev.txt
├── pyproject.toml
├── Dockerfile
├── LICENSE
├── .github/workflows/ci.yml
├── .dockerignore
├── README.md
├── .gitignore
└── tests/
    ├── test_train_model.py
    ├── test_model_bundle.py
    ├── test_knn_threshold.py
    ├── test_threshold_explorer.py
    ├── test_milestone_a.py
    ├── test_milestone_b.py
    └── test_api.py
```

The dataset and generated model artifact are excluded from version control.

## Setup and Usage

### Requirements

- Python 3.11 or 3.12
- pip
- The expected `diabetes.csv` dataset

### 1. Use an isolated directory

```bash
git clone https://github.com/sarkarsubir408/diabetes-prediction-ml.git
cd diabetes-prediction-ml
```

The manual setup below is optional when using `Start.cmd`. If you only want
the validation explorer, install dependencies and skip to step 7.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation scripts, you can use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

**macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### 4. Add the dataset

Place your authorized copy of `diabetes.csv` in the project root, alongside `train_model.py`.

### 5. Train and evaluate the model

```bash
python train_model.py
```

This creates `diabetes_model.joblib` only if absent and prints the evaluation metrics. For the verified example, prefer `python verify_local.py`, which checks the source checksum before training.

### 6. Run the tests

```bash
python -m pytest -q
```

The earlier 31-test suite passed on Python 3.12 on 17 December 2026, including when invoked from another working directory. Milestone A expanded the suite to 68 tests and Milestone B to 81. Tests cover dataset validation and preprocessing, shared model-bundle validation, API health, strict request validation, model loading/reloading, inference errors, and OpenAPI routes. The GitHub Actions workflow is configured to run Ruff and the complete suite on Python 3.11 and 3.12. Automated tests use fictional fixtures and do not establish model validity or guarantee performance on other data.

### 7. Launch the Streamlit app

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually `http://localhost:8501`.

The prediction form requires the locally generated model artifact. The explorer reads saved aggregate results independently. It is intended for local educational use; do not expose it publicly or enter real patient information.

**Security note:** Only load model artifacts you created or otherwise trust. Joblib/pickle-based artifacts can execute code when loaded.

### 8. Run the FastAPI service

After training has created `diabetes_model.joblib`, start the API:

```bash
python -m uvicorn api:app --reload
```

- `GET http://127.0.0.1:8000/health` reports API liveness; `model_available` is true only when the model bundle loads and passes schema/feature-order validation (a corrupt file reports `false`). Replacing the model file is picked up automatically without a restart.
- `GET http://127.0.0.1:8000/ready` verifies a fictional inference and returns 503 if the model is unavailable or cannot predict.
- `POST http://127.0.0.1:8000/predict` validates one feature record and returns the model's dataset class.
- `http://127.0.0.1:8000/docs` provides the generated Swagger UI; `/openapi.json` provides the schema.

Both interfaces read `DIABETES_MODEL_PATH` when set, otherwise they use the local model beside the source. Only point this at a trusted artifact. The shared loader checks model and feature metadata and rejects incompatible recorded scikit-learn versions. Older trusted bundles without metadata can still pass structural checks.

The API uses the same serialized scikit-learn pipeline and feature order as the Streamlit app. It does not persist request bodies or log submitted feature values. Invalid requests receive a sanitized HTTP 422; a missing or unreadable model returns HTTP 503, and inference failures return HTTP 500. The endpoint returns a class label, not a probability or clinical risk estimate. Use synthetic examples only.

Example request with invented values in Windows PowerShell:

```powershell
$body = '{"pregnancies":5,"glucose":200,"blood_pressure":100,"skin_thickness":30,"insulin":250,"bmi":45.0,"diabetes_pedigree_function":1.2,"age":60}'
curl.exe -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d $body
```

On macOS or Linux, use the same JSON body with `curl` instead of `curl.exe`.

### 9. Build and run the API container

Docker must be installed and running. The image intentionally excludes the dataset and generated model. Build the API image:

```bash
docker build -t diabetes-ml-demo .
```

After training locally, run it with the generated model mounted read-only. PowerShell example:

```powershell
$ModelPath = (Resolve-Path .\diabetes_model.joblib).Path
docker run --rm --publish 127.0.0.1:8000:8000 `
  --mount "type=bind,source=$ModelPath,target=/app/diabetes_model.joblib,readonly" `
  diabetes-ml-demo
```

The host port is explicitly bound to loopback so the example does not publish the service to other network interfaces. The health endpoint remains available without a model and reports `model_available: false`; `/predict` returns HTTP 503 until a valid artifact is mounted. The image installs only the slim pinned `requirements-api.txt` (no Streamlit) and runs as a non-root user. This is a local container prototype, not a cloud deployment. On 2026-11-30, the image built and the runtime checks described above passed on Docker Desktop 4.100.1 / Docker Engine 29.9.3.

## Current Limitations

- The model has not been clinically validated.
- A single train/test split does not establish generalization to other populations.
- The dataset may be small or unrepresentative of the population where a model might be used.
- Zero-as-missing handling depends on the dataset version and its documentation.
- KNN probability outputs are not automatically calibrated clinical-risk estimates.
- The model has not been established as suitable for clinical decision-making.
- The API and container are educational local prototypes; no production hosting, authentication, rate limiting, or clinical safeguards are provided.
- Direct dependencies are pinned in `requirements.txt`, `requirements-api.txt` and `requirements-dev.txt`, but transitive dependencies are not fully locked and `python:3.11-slim` is a moving tag, so future builds may still resolve different transitive versions.
- Automated API tests use a synthetic model fixture. Separate manual checks compared FastAPI and Streamlit outputs with direct predictions from the regenerated local model using synthetic inputs; broader UI, load, and security testing has not been performed.
- The earlier Docker smoke check covered local startup and requests only. The container now runs as a non-root user, but keep this prototype local; authentication and rate limiting are still not provided if it were exposed.
- External validation, calibration assessment, subgroup analysis, and more rigorous evaluation would be necessary for research beyond this educational demonstration.

## Future Improvements

- Add reproducible experiment tracking and a full transitive dependency lockfile.
- Add automated application-level regression tests for shared preprocessing if the inference interfaces change.
- Investigate calibration only with an appropriate separate evaluation plan.
- Improve application logging, input handling, and deployment security if the project is extended.

## License

MIT — see [LICENSE](LICENSE). The license covers this code only; confirm the dataset's own terms separately, as a code license does not license the dataset.
