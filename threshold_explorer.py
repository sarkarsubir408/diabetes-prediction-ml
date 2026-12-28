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


def _build_tradeoff_svg(rows: list[dict], active_cutoff: int) -> str:
    """Build a responsive inline SVG of verified precision, recall, and F1 curves."""
    x0, x1 = 48.0, 500.0
    y_top, y_bot = 22.0, 192.0
    height = y_bot - y_top

    def x_pos(cutoff: int) -> float:
        return x0 + (cutoff / 13.0) * (x1 - x0)

    def y_pos(value: float) -> float:
        return y_bot - value * height

    scored = [(r["cutoff"], metrics(r)) for r in rows]
    p_pts = " ".join(f"{x_pos(c):.1f},{y_pos(m['precision']):.1f}" for c, m in scored)
    r_pts = " ".join(f"{x_pos(c):.1f},{y_pos(m['recall']):.1f}" for c, m in scored)
    f_pts = " ".join(f"{x_pos(c):.1f},{y_pos(m['f1']):.1f}" for c, m in scored)

    cur_x = x_pos(active_cutoff)
    cur_m = scored[active_cutoff][1]
    def_x = x_pos(7)

    grid_lines = []
    for pct in (0, 25, 50, 75, 100):
        y = y_pos(pct / 100.0)
        stroke = "#74777E" if pct == 0 else "#C3C6CE"
        dash = "" if pct == 0 else ' stroke-dasharray="3 3"'
        grid_lines.append(
            f'<line x1="{x0:.0f}" y1="{y:.1f}" x2="{x1:.0f}" y2="{y:.1f}" '
            f'stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        if pct in (0, 50, 100):
            grid_lines.append(
                f'<text x="{x0 - 8:.0f}" y="{y + 4:.1f}" text-anchor="end" fill="#43474D" '
                f'font-size="10.5" font-family="ui-monospace, monospace">{pct}%</text>'
            )

    x_ticks = []
    for tick in (0, 5, 7, 10, 13):
        tx = x_pos(tick)
        x_ticks.append(
            f'<text x="{tx:.1f}" y="{y_bot + 18:.0f}" text-anchor="middle" fill="#43474D" '
            f'font-size="10.5" font-family="ui-monospace, monospace">{tick}</text>'
        )

    return (
        '<div style="background:#EFF4FF;border:1px solid #C3C6CE;border-radius:12px;'
        'padding:0.85rem;">'
        '<svg viewBox="0 0 520 222" width="100%" role="img" '
        'aria-label="Verified validation precision, recall, and F1 across vote cutoffs 0 to 13">'
        + "".join(grid_lines)
        + f'<line x1="{x0:.0f}" y1="{y_top:.0f}" x2="{x0:.0f}" y2="{y_bot:.0f}" '
        'stroke="#74777E" stroke-width="1.2"/>'
        + f'<line x1="{def_x:.1f}" y1="{y_top:.0f}" x2="{def_x:.1f}" y2="{y_bot:.0f}" '
        'stroke="#74777E" stroke-width="1" stroke-dasharray="2 3" opacity="0.65"/>'
        + f'<polyline fill="none" stroke="#00152A" stroke-width="2.5" '
        f'stroke-linejoin="round" points="{p_pts}"/>'
        + f'<polyline fill="none" stroke="#006A63" stroke-width="2.5" '
        f'stroke-linejoin="round" points="{r_pts}"/>'
        + f'<polyline fill="none" stroke="#1E40AF" stroke-width="2" '
        f'stroke-dasharray="5 3" stroke-linejoin="round" points="{f_pts}"/>'
        + f'<line x1="{cur_x:.1f}" y1="{y_top:.0f}" x2="{cur_x:.1f}" y2="{y_bot:.0f}" '
        'stroke="#346EF6" stroke-width="2" stroke-dasharray="4 3"/>'
        + f'<circle cx="{cur_x:.1f}" cy="{y_pos(cur_m["precision"]):.1f}" r="4.5" '
        'fill="#00152A" stroke="#FFFFFF" stroke-width="1.5"/>'
        + f'<circle cx="{cur_x:.1f}" cy="{y_pos(cur_m["recall"]):.1f}" r="4.5" '
        'fill="#006A63" stroke="#FFFFFF" stroke-width="1.5"/>'
        + f'<circle cx="{cur_x:.1f}" cy="{y_pos(cur_m["f1"]):.1f}" r="4" '
        'fill="#1E40AF" stroke="#FFFFFF" stroke-width="1.5"/>' + "".join(x_ticks) + "</svg></div>"
    )


def main():
    import pandas as pd
    import streamlit as st

    from ui_components import (
        inject_theme,
        render_footer,
        render_header,
        render_hero,
        render_html,
    )

    st.set_page_config(
        page_title="Threshold Explorer — Diabetes Prediction ML Lab",
        page_icon="📊",
        layout="wide",
    )
    inject_theme()
    render_header("thresholds", "k = 13 · n = 614 OOF")
    st.warning(
        "Educational validation only. No diagnosis, screening or future-risk estimates. "
        "The slider never changes the prediction app or API."
    )
    try:
        d = load_results()
    except (ValueError, OSError, TypeError, KeyError):
        st.error("The validation report is missing or invalid.")
        st.stop()

    render_hero(
        "Threshold Explorer: Vote Cutoff",
        "Verified Milestone A aggregate out-of-fold validation results across 614 training "
        "records (five-fold stratified CV, fixed k = 13). Lower cutoffs capture more recorded "
        "positives (higher recall) and can raise false positives. Higher cutoffs favor precision.",
    )
    st.caption(
        "614 training records · five-fold out-of-fold predictions · fixed k = 13. "
        "The 154 historical test records were excluded from threshold selection. "
        "These reused validation results have no independent validation."
    )
    st.write(
        "Moving from 7 to 5 votes catches 41 more positive labels but adds 65 false alarms. "
        "Recall rises from 60.3% to 79.4% while precision falls from 70.9% to 59.0%."
    )

    render_html(
        '<div class="ml-card-soft" style="padding:0.9rem 1.1rem;margin-bottom:0.6rem;">'
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.5rem;">'
        "<strong>Positive-Class Vote Cutoff (k = 13)</strong>"
        '<span class="ml-pill">Saved aggregate validation only</span>'
        "</div>"
        '<p class="ml-card-subtitle">'
        "0 = Permissive (higher recall) · 5 = Highest pooled validation F1 · "
        "7 = Default majority rule · 13 = Strict (higher precision)"
        "</p></div>"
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

    cm_col, chart_col = st.columns([5, 7], gap="large")
    with cm_col:
        st.subheader("Confusion matrix — counts")
        st.dataframe(
            pd.DataFrame(
                [[cur["tn"], cur["fp"]], [cur["fn"], cur["tp"]]],
                index=["Actual 0", "Actual 1"],
                columns=["Predicted 0", "Predicted 1"],
            ),
            width="stretch",
        )
        render_html(
            f"""
            <div class="ml-cm-grid" role="region" aria-label="Confusion matrix visual summary">
              <div></div>
              <div class="ml-cm-axis">Predicted 0</div>
              <div class="ml-cm-axis">Predicted 1</div>
              <div class="ml-cm-axis ml-cm-axis-row">Actual 0</div>
              <div class="ml-cm-cell ml-cm-tn">
                <span class="ml-cm-label">True Neg (TN)</span>
                <span class="ml-cm-val">{cur["tn"]}</span>
              </div>
              <div class="ml-cm-cell ml-cm-err">
                <span class="ml-cm-label">False Pos (FP)</span>
                <span class="ml-cm-val">{cur["fp"]}</span>
              </div>
              <div class="ml-cm-axis ml-cm-axis-row">Actual 1</div>
              <div class="ml-cm-cell ml-cm-err">
                <span class="ml-cm-label">False Neg (FN)</span>
                <span class="ml-cm-val">{cur["fn"]}</span>
              </div>
              <div class="ml-cm-cell ml-cm-tp">
                <span class="ml-cm-label">True Pos (TP)</span>
                <span class="ml-cm-val">{cur["tp"]}</span>
              </div>
            </div>
            """
        )
        left, right = st.columns(2)
        left.metric(
            "Missed labels (FN)",
            cur["fn"],
            cur["fn"] - base["fn"] or None,
            delta_color="inverse",
        )
        right.metric(
            "False alarms (FP)", cur["fp"], cur["fp"] - base["fp"] or None, delta_color="inverse"
        )

    with chart_col:
        st.subheader("Precision–recall trade-off")
        render_html(
            '<div class="ml-legend">'
            '<span class="ml-legend-item">'
            '<span class="ml-swatch" style="background:#00152A;"></span>Precision</span>'
            '<span class="ml-legend-item">'
            '<span class="ml-swatch" style="background:#006A63;"></span>Recall</span>'
            '<span class="ml-legend-item">'
            '<span class="ml-swatch" style="background:#1E40AF;"></span>F1 (dashed)</span>'
            '<span class="ml-legend-item">'
            '<span class="ml-swatch" style="background:#346EF6;"></span>'
            f"Active ({cutoff}/13)</span>"
            "</div>"
        )
        render_html(_build_tradeoff_svg(d["rows"], cutoff))
        st.caption(
            f"At {cutoff}/13 votes: Precision {cur['precision']:.1%}, "
            f"Recall {cur['recall']:.1%}, F1 {cur['f1']:.1%}. "
            "Curves use verified counts from threshold_validation_results.json."
        )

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

    render_html(
        """
        <div class="ml-card-soft" role="region"
             aria-label="Separate historical held-out test baseline">
          <div class="ml-card-header" style="margin-bottom:0.4rem;">
            <div>
              <h2 class="ml-card-title">Historical Held-Out Test Split (Separate from Slider)</h2>
              <p class="ml-card-subtitle">
                154 held-out records from README.md · Excluded from threshold selection ·
                Default majority rule (k = 13)
              </p>
            </div>
            <span class="ml-pill ml-pill-navy">n = 154 test split</span>
          </div>
          <div class="ml-hist-grid">
            <div class="ml-hist-stat">
              <div class="ml-hist-label">Test Accuracy</div>
              <div class="ml-hist-val">71.4%</div>
            </div>
            <div class="ml-hist-stat">
              <div class="ml-hist-label">Test Precision</div>
              <div class="ml-hist-val">60.9%</div>
            </div>
            <div class="ml-hist-stat">
              <div class="ml-hist-label">Test Recall</div>
              <div class="ml-hist-val">51.9%</div>
            </div>
            <div class="ml-hist-stat">
              <div class="ml-hist-label">Test F1</div>
              <div class="ml-hist-val">56.0%</div>
            </div>
          </div>
          <p class="ml-card-subtitle" style="margin-top:0.65rem;">
            Historical confusion matrix: TN = 82, FP = 18, FN = 26, TP = 28.
            These numbers come from a separate split and must not be compared directly as
            independent validation for the 5/13 cutoff.
          </p>
        </div>
        """
    )

    with st.expander("All 14 verified cutoffs (0–13)"):
        all_rows = pd.DataFrame(
            [
                {
                    "Votes": f"{r['cutoff']}/13",
                    "Accuracy": f"{metrics(r)['accuracy']:.1%}",
                    "Precision": f"{metrics(r)['precision']:.1%}",
                    "Recall": f"{metrics(r)['recall']:.1%}",
                    "F1": f"{metrics(r)['f1']:.1%}",
                    "TN": r["tn"],
                    "FP": r["fp"],
                    "FN": r["fn"],
                    "TP": r["tp"],
                }
                for r in d["rows"]
            ]
        )
        st.dataframe(all_rows, hide_index=True, width="stretch")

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

    render_footer()


if __name__ == "__main__":
    main()
