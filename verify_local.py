"""Private, local verification of the educational checkpoint. No uploads."""

import argparse
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import sklearn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

import knn_threshold
import train_model
from model_bundle import load_bundle
from threshold_explorer import KEYS, load_results

ROOT = Path(__file__).resolve().parent


def original_csv():
    """Consider only named local locations. Never accept different or reordered bytes."""
    explicit = os.getenv("DIABETES_CSV_PATH")
    paths = (
        [Path(explicit)]
        if explicit
        else [
            ROOT / "diabetes.csv",
            Path.home() / "Downloads" / "diabetes.csv",
        ]
    )
    for path in paths:
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == knn_threshold.CSV_SHA:
            return path
    raise SystemExit(
        "Original CSV not found or hash mismatch. Set DIABETES_CSV_PATH to the "
        "verified original file. No substitute data will be used."
    )


def verify():
    path = original_csv()
    model_path = train_model.MODEL_PATH
    if not model_path.exists():
        train_model.main(path)
    bundle = load_bundle(model_path)
    model = bundle["model"]
    if model[-1].n_neighbors != 13 or model[-1].n_samples_fit_ != 614:
        raise SystemExit("Expected the original 13-neighbor model fitted on 614 rows.")
    if bundle.get("metadata", {}).get("dataset_sha256", knn_threshold.CSV_SHA) != (
        knn_threshold.CSV_SHA
    ):
        raise SystemExit("Model and CSV provenance differ.")

    X, y = train_model.load_dataset(path)
    # Fixed decisions. No held-out scores inform threshold selection.
    rows, best = knn_threshold.experiment(X, y)
    report = load_results()
    for row, saved in zip(rows, report["rows"], strict=True):
        if {k: getattr(row, k) for k in ("cutoff", *KEYS)} != saved:
            raise SystemExit(f"Validation mismatch at cutoff {row.cutoff}.")
    if best.cutoff != report["selected_cutoff"]:
        raise SystemExit("F1 selection differs from the saved experiment.")

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cm = confusion_matrix(y_test, model.predict(X_test), labels=[0, 1]).tolist()
    if cm != [[82, 18], [26, 28]]:
        raise SystemExit(f"Historical baseline differs. Observed confusion matrix {cm}.")
    print(f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__}")
    print(f"Verified historical matrix {cm} and all 14 validation rows.")
    print("Default", rows[7])
    print("Selected", best)
    print("Educational classification only. No independent validation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    verify()
    if args.launch:
        # Launch only the model just verified, even with an inherited API override.
        env = dict(os.environ, DIABETES_MODEL_PATH=str(train_model.MODEL_PATH))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.address=127.0.0.1",
                "--browser.serverAddress=localhost",
                "--browser.gatherUsageStats=false",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
