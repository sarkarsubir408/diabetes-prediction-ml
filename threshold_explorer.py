"""Educational KNN decision threshold explorer; aggregate validation only."""

import json
from pathlib import Path

from knn_threshold import CSV_SHA

DATA = Path(__file__).resolve().with_name("threshold_validation_results.json")
KEYS = ("tn", "fp", "fn", "tp")


def metrics(row):
    tn, fp, fn, tp = (row[k] for k in KEYS)

    def ratio(num, den):
        return num / den if den else 0.0

    return {
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def validate_results(data):
    if not isinstance(data, dict) or data.get("dataset_sha256") != CSV_SHA:
        raise ValueError("Unexpected dataset checksum.")
    if data.get("checkpoint") != "8e3814c":
        raise ValueError("Unexpected baseline.")
    for key in ("source", "validation", "verification"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError("Missing protocol details.")
    rows = data.get("rows")
    if not isinstance(rows, list) or len(rows) != 14:
        raise ValueError("Expected all 14 integer vote cutoffs.")
    if (data.get("default_cutoff"), data.get("selected_cutoff")) != (7, 5):
        raise ValueError("Unexpected benchmark default or selected cutoff.")
    for i, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or set(row) != {"cutoff", *KEYS}
            or type(row["cutoff"]) is not int
            or row["cutoff"] != i
        ):
            raise ValueError("Unexpected row or cutoff.")
        if any(type(row[k]) is not int or row[k] < 0 for k in KEYS):
            raise ValueError("Confusion counts must be nonnegative integers.")
        if row["tn"] + row["fp"] != 400 or row["fn"] + row["tp"] != 214:
            raise ValueError("Validation class counts changed.")
        if i == 0 and (row["tn"] or row["fn"]):
            raise ValueError("Zero votes must classify every record as positive.")
        if i and (row["tp"] > rows[i - 1]["tp"] or row["fp"] > rows[i - 1]["fp"]):
            raise ValueError("Counts do not follow increasing vote cutoffs.")
    best = max(rows, key=lambda r: (metrics(r)["f1"], -abs(r["cutoff"] - 7), r["cutoff"]))
    if best["cutoff"] != data["selected_cutoff"]:
        raise ValueError("Recorded F1-selected cutoff disagrees with counts.")
    return data


def load_results(path=DATA):
    return validate_results(json.loads(Path(path).read_text(encoding="utf-8")))


def main():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="KNN Threshold Explorer", page_icon="📊", layout="wide")
    st.title("KNN Decision Threshold")
    st.warning(
        "Educational validation only. No diagnosis, screening or future-risk estimates. "
        "The slider never changes the prediction app or API."
    )
    try:
        d = load_results()
    except (ValueError, OSError, TypeError, KeyError):
        st.error("The validation report is missing or invalid.")
        st.stop()
    st.caption(
        "614 training records · five-fold out-of-fold predictions · fixed k = 13. "
        "The 154 historical test records were excluded from threshold selection. "
        "These reused validation results have no independent validation."
    )
    st.write(
        "Moving from 7 to 5 votes catches 41 more positive labels but adds 65 false alarms. "
        "Recall rises from 60.3% to 79.4% while precision falls from 70.9% to 59.0%."
    )
    cutoff = st.slider(
        "Minimum positive votes out of 13",
        0,
        13,
        7,
        help="Seven is the original majority rule. Five maximized pooled validation F1.",
    )
    cur = metrics(d["rows"][cutoff])
    base = metrics(d["rows"][7])
    best = metrics(d["rows"][5])
    st.caption(
        f"Current {cutoff}/13 · Default 7/13 · Highest validation F1 at 5/13. "
        "Deltas are percentage points from the default."
    )
    cols = st.columns(4)
    for col, k, label in zip(
        cols, ("accuracy", "precision", "recall", "f1"), ("Accuracy", "Precision", "Recall", "F1")
    ):
        col.metric(
            label,
            f"{cur[k]:.1%}",
            f"{100 * (cur[k] - base[k]):+.1f} pp vs default" if cur[k] != base[k] else None,
        )
    st.subheader("Confusion matrix — counts")
    st.dataframe(
        pd.DataFrame(
            [[cur["tn"], cur["fp"]], [cur["fn"], cur["tp"]]],
            index=["Actual negative", "Actual positive"],
            columns=["Predicted negative", "Predicted positive"],
        ),
        width="stretch",
    )
    left, right = st.columns(2)
    left.metric(
        "Missed positive labels (FN)",
        cur["fn"],
        cur["fn"] - base["fn"] or None,
        delta_color="inverse",
    )
    right.metric(
        "False alarms (FP)", cur["fp"], cur["fp"] - base["fp"] or None, delta_color="inverse"
    )
    st.subheader("Precision–recall trade-off")
    trend = pd.DataFrame(
        [
            {
                "Votes": row["cutoff"],
                **{k: 100 * metrics(row)[k] for k in ("precision", "recall", "f1")},
            }
            for row in d["rows"]
        ]
    )
    st.line_chart(trend, x="Votes", y=["precision", "recall", "f1"])
    st.subheader("Default vs. selected vs. current")
    comparison = pd.DataFrame(
        [
            {
                "Decision": name,
                **{k: f"{m[k]:.1%}" for k in ("accuracy", "precision", "recall", "f1")},
                "False positives": m["fp"],
                "False negatives": m["fn"],
            }
            for name, m in [
                ("Default (7/13)", base),
                ("Selected (5/13)", best),
                (f"Current ({cutoff}/13)", cur),
            ]
        ]
    )
    st.dataframe(comparison, hide_index=True, width="stretch")
    with st.expander("Evaluation protocol and limitations"):
        st.write(d["source"])
        st.write(d["validation"])
        st.write(d["verification"])
        st.write(
            "F1 was selected and measured on the same validation predictions. "
            "The selected result may be optimistic. Measurement timing, label timing "
            "and provenance are uncertain. The historical test F1 of 56.0% comes from "
            "a different split. The slider uses saved counts only."
        )
        st.code(d["dataset_sha256"], language=None)


if __name__ == "__main__":
    main()
