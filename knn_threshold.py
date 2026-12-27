"""Milestone A. Educational validation only. Run beside train_model.py."""

import argparse
import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_model import load_dataset

CSV_SHA = "698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72"
K, DEFAULT = 13, 7


class Row(NamedTuple):
    cutoff: int
    f1: float
    precision: float
    recall: float
    tn: int
    fp: int
    fn: int
    tp: int


def sweep(y, votes):
    rows = []

    for c in range(K + 1):
        tn, fp, fn, tp = map(
            int, confusion_matrix(y, votes >= c, labels=[0, 1]).ravel()
        )

        rows.append(Row(
            c,
            2 * tp / (2 * tp + fp + fn or 1),
            tp / (tp + fp or 1),
            tp / (tp + fn or 1),
            tn, fp, fn, tp,
        ))

    best = max(
        rows,
        key=lambda r: (r.f1, -abs(r.cutoff - DEFAULT), r.cutoff),
    )
    return rows, best


def experiment(X, y):
    # Reconstruct the historical split and discard test indices.
    train, _ = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    X, y = X.iloc[train], y.iloc[train]

    if len(train) != 614 or y.value_counts().to_dict() != {0: 400, 1: 214}:
        raise ValueError(
            "Unexpected training partition. Check the original CSV and split."
        )

    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=K, weights="uniform"),
    )

    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    # Each row is scored by a pipeline fitted without that row.
    # Binary class columns are ordered [0, 1].
    p = cross_val_predict(
        pipe, X, y, cv=cv, method="predict_proba"
    )[:, 1]

    votes = np.rint(K * p).astype(int)
    return sweep(y, votes)


def run(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CSV_SHA:
        raise ValueError(
            "CSV differs from the December file. Stop and check row identity."
        )

    X, y = load_dataset(path)

    if len(y) != 768:
        raise ValueError("Expected 768 rows.")

    rows, best = experiment(X, y)

    print("Educational validation only | sklearn", sklearn.__version__)
    print("614 pooled out-of-fold rows | 154 historical test rows excluded")
    print("Votes     F1  Precision  Recall    TN   FP   FN   TP")

    for r in rows:
        tag = " default" if r.cutoff == DEFAULT else ""

        if r == best:
            tag += " selected"

        print(
            f"{r.cutoff:2}/13 {r.f1:6.3f}  {r.precision:8.3f}"
            f"  {r.recall:6.3f}  {r.tn:4} {r.fp:4}"
            f" {r.fn:4} {r.tp:4}{tag}"
        )

    print(
        "Exploratory selection on reused records. "
        "No independent or clinical validation."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    run(parser.parse_args().csv)
