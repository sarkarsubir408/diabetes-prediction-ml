# Diabetes Prediction: KNN Classification Demo

An educational machine learning project that uses Python and scikit-learn to demonstrate diabetes-outcome classification with a K-Nearest Neighbors (KNN) model. It includes the existing Streamlit interface and a small FastAPI REST service for local learning and testing.

The project includes data preprocessing, cross-validation, hyperparameter tuning, model evaluation, automated tests, and a local interactive web interface.

> **Medical disclaimer:** This project is for educational purposes only. It is not clinically validated and must not be used to diagnose diabetes, estimate individual clinical risk, or guide treatment. Model predictions are not a substitute for professional medical assessment.

## Project Results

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

### Latest local validation (2026-11-30)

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
├── app.py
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
    └── test_api.py
```

The dataset and generated model artifact are excluded from version control.

## Setup and Usage

### Requirements

- Python 3.11 or newer
- pip
- The expected `diabetes.csv` dataset

### 1. Clone the repository

```bash
git clone https://github.com/sarkarsubir408/diabetes-prediction-ml.git
cd diabetes-prediction-ml
```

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

This generates `diabetes_model.joblib` and prints the evaluation metrics.

### 6. Run the tests

```bash
python -m pytest -q
```

The suite passed 31 tests (Python 3.12, 2026-12-17), including when invoked from a different working directory. Tests cover dataset validation and preprocessing, shared model-bundle validation, API health, strict request validation, model loading/reloading, inference errors, and OpenAPI routes. GitHub Actions CI runs ruff and the suite on Python 3.11 and 3.12. They use synthetic fixtures and do not establish model validity or guarantee performance on other data.

### 7. Launch the Streamlit app

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually `http://localhost:8501`.

The Streamlit app requires the locally generated model artifact. It is intended for local educational use; do not expose it publicly or enter real patient information.

**Security note:** Only load model artifacts you created or otherwise trust. Joblib/pickle-based artifacts can execute code when loaded.

### 8. Run the FastAPI service

After training has created `diabetes_model.joblib`, start the API:

```bash
python -m uvicorn api:app --reload
```

- `GET http://127.0.0.1:8000/health` reports API liveness; `model_available` is true only when the model bundle loads and passes schema/feature-order validation (a corrupt file reports `false`). Replacing the model file is picked up automatically without a restart.
- `POST http://127.0.0.1:8000/predict` validates one feature record and returns the model's dataset class.
- `http://127.0.0.1:8000/docs` provides the generated Swagger UI; `/openapi.json` provides the schema.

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
- Direct dependencies are pinned in `requirements.txt` / `requirements-api.txt`, but transitive dependencies are not fully locked and `python:3.11-slim` is a moving tag, so future builds may still resolve different transitive versions.
- Automated API tests use a synthetic model fixture. Separate manual checks compared FastAPI and Streamlit outputs with direct predictions from the regenerated local model using synthetic inputs; broader UI, load, and security testing has not been performed.
- Docker validation was a local smoke check, not a load, penetration, cross-host, or production deployment test. The container now runs as a non-root user, but keep this prototype local; authentication and rate limiting are still not provided if it were exposed.
- External validation, calibration assessment, subgroup analysis, and more rigorous evaluation would be necessary for research beyond this educational demonstration.

## Future Improvements

- Compare KNN against simple baseline models.
- Add reproducible experiment tracking and a full transitive dependency lockfile.
- Add automated application-level regression tests for shared preprocessing if the inference interfaces change.
- Evaluate performance across repeated splits or a suitable nested cross-validation design.
- Investigate calibration and threshold selection only with a clearly defined evaluation plan and adequate data.
- Improve application logging, input handling, and deployment security if the project is extended.

## License

MIT — see [LICENSE](LICENSE). The license covers this code only; confirm the dataset's own terms separately, as a code license does not license the dataset.
