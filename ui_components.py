"""Shared Streamlit UI components and CSS for the educational diabetes ML demo.

Uses the approved Stitch navy, teal, and light-surface palette with local system
font fallbacks and inline SVGs (no external CDNs or network requests).
"""

from html import escape

import streamlit as st

# Design tokens from approved Stitch exports.
PRIMARY = "#00152A"
PRIMARY_CONTAINER = "#102A43"
SECONDARY = "#006A63"
SECONDARY_SOFT = "#E6F7F5"
TERTIARY = "#1E40AF"
ACCENT_BLUE = "#346EF6"
NAVY_SOFT = "#E9F1FF"
SURFACE = "#F8F9FF"
SURFACE_LOW = "#EFF4FF"
SURFACE_HIGH = "#DCE9FF"
SURFACE_WHITE = "#FFFFFF"
TEXT_PRIMARY = "#0B1C30"
TEXT_MUTED = "#43474D"
BORDER = "#C3C6CE"

NAV_ITEMS = (
    ("model_demo", "Model Demo", "app.py"),
    ("thresholds", "Threshold Explorer", "pages/2_KNN_Decision_Threshold.py"),
    ("about", "About the Model", "pages/3_About_the_Model.py"),
)

GLOBAL_CSS = """
<style>
  :root {
    --ml-primary: #00152A;
    --ml-primary-container: #102A43;
    --ml-secondary: #006A63;
    --ml-secondary-soft: #E6F7F5;
    --ml-tertiary: #1E40AF;
    --ml-accent-blue: #346EF6;
    --ml-navy-soft: #E9F1FF;
    --ml-surface: #F8F9FF;
    --ml-surface-low: #EFF4FF;
    --ml-surface-white: #FFFFFF;
    --ml-text: #0B1C30;
    --ml-muted: #43474D;
    --ml-border: #C3C6CE;
    --ml-radius-sm: 6px;
    --ml-radius-md: 12px;
    --ml-radius-lg: 16px;
    --ml-font-display: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    --ml-font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }

  /* Hide default Streamlit sidebar nav in favor of top segmented navigation */
  [data-testid="stSidebarNav"],
  [data-testid="collapsedControl"] {
    display: none;
  }

  .stApp {
    background-color: var(--ml-surface);
    color: var(--ml-text);
    font-family: var(--ml-font-display);
  }

  .block-container {
    max-width: 1120px;
    padding-top: 3.25rem;
    padding-bottom: 2.5rem;
  }

  /* Typography & accessibility */
  h1, h2, h3 {
    color: var(--ml-text);
    letter-spacing: -0.02em;
  }

  a:focus-visible,
  button:focus-visible,
  input:focus-visible,
  [role="slider"]:focus-visible {
    outline: 2px solid var(--ml-accent-blue) !important;
    outline-offset: 2px !important;
  }

  /* Header brand strip */
  .ml-brand-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    background: var(--ml-surface-white);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.75rem;
  }

  .ml-brand-group {
    min-width: 0;
    display: flex;
    align-items: center;
    gap: 0.75rem;
  }

  .ml-brand-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: var(--ml-primary);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }

  .ml-brand-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--ml-text);
    line-height: 1.25;
  }

  .ml-brand-sub {
    font-size: 0.82rem;
    color: var(--ml-muted);
    line-height: 1.3;
  }

  .ml-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.7rem;
    border-radius: 9999px;
    background: var(--ml-secondary-soft);
    color: var(--ml-secondary);
    border: 1px solid var(--ml-border);
    font-size: 0.78rem;
    font-weight: 600;
    font-family: var(--ml-font-mono);
    white-space: nowrap;
  }

  .ml-pill-navy {
    background: var(--ml-navy-soft);
    color: var(--ml-primary);
  }

  /* Navigation bar wrapper styling */
  [data-testid="stPageLink"] a {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    min-height: 42px;
    border-radius: 8px;
    border: 1px solid var(--ml-border);
    background: var(--ml-surface-low);
    color: var(--ml-text);
    font-weight: 600;
    font-size: 0.9rem;
    text-decoration: none;
    transition: background-color 120ms ease-out, border-color 120ms ease-out;
  }

  [data-testid="stPageLink"] a:hover {
    background: #DCE9FF;
    border-color: var(--ml-primary);
  }

  [data-testid="stPageLink"] a p {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--ml-primary);
  }

  [data-testid="stPageLink"] a[disabled],
  [data-testid="stPageLink"] a[disabled] span,
  [data-testid="stPageLink"] a[disabled] p {
    opacity: 1 !important;
    color: white !important;
  }

  [data-testid="stPageLink"] a[disabled] {
    background: var(--ml-primary) !important;
    color: #FFFFFF !important;
    border-color: var(--ml-primary) !important;
    border-radius: 8px;
    min-height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 600;
    font-size: 0.9rem;
    opacity: 1 !important;
  }

  .ml-nav-fallback {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.4rem;
    background: var(--ml-surface-low);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 0.35rem;
    margin-bottom: 1rem;
  }

  .ml-nav-fallback-item {
    text-align: center;
    padding: 0.5rem 0.6rem;
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--ml-muted);
  }

  .ml-nav-fallback-item.active {
    background: var(--ml-primary);
    color: #FFFFFF;
  }

  /* Educational disclaimer banner */
  .ml-disclaimer {
    overflow-wrap: anywhere;
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
    background: var(--ml-surface-low);
    border: 1px solid var(--ml-border);
    border-left: 4px solid var(--ml-secondary);
    border-radius: var(--ml-radius-md);
    padding: 0.9rem 1.15rem;
    margin: 0.6rem 0 1.25rem 0;
  }

  .ml-disclaimer-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ml-text);
    margin: 0 0 0.2rem 0;
  }

  .ml-disclaimer-text {
    font-size: 0.86rem;
    color: var(--ml-muted);
    line-height: 1.45;
    margin: 0;
  }

  /* Page hero header */
  .ml-hero {
    margin-bottom: 1.15rem;
  }

  .stApp .ml-hero h1 {
    padding: 0;
    font-size: clamp(1.45rem, 2.4vw, 2rem);
    font-weight: 700;
    line-height: 1.2;
    margin: 0 0 0.35rem 0;
    color: var(--ml-text);
  }

  .ml-hero p {
    font-size: 0.96rem;
    color: var(--ml-muted);
    line-height: 1.5;
    margin: 0;
    max-width: 72ch;
  }

  /* Cards */
  .ml-card {
    background: var(--ml-surface-white);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-lg);
    padding: 1.25rem;
    margin-bottom: 1rem;
  }

  .ml-card-soft {
    background: var(--ml-surface-low);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-lg);
    padding: 1.25rem;
    margin-bottom: 1rem;
  }

  .ml-card-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.75rem;
    border-bottom: 1px solid var(--ml-border);
    padding-bottom: 0.75rem;
    margin-bottom: 0.9rem;
  }

  .stApp .ml-card-header h2.ml-card-title {
    padding: 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ml-text);
    margin: 0;
  }

  .ml-card-subtitle {
    font-size: 0.82rem;
    color: var(--ml-muted);
    margin: 0.15rem 0 0 0;
  }

  /* Empty state & result states */
  .ml-empty-state {
    background: var(--ml-surface-low);
    border: 1px dashed var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 1.5rem 1.1rem;
    text-align: center;
  }

  .ml-empty-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--ml-text);
    margin: 0.4rem 0 0.25rem 0;
  }

  .ml-empty-text {
    font-size: 0.88rem;
    color: var(--ml-muted);
    margin: 0;
    line-height: 1.45;
  }

  .ml-result-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 1rem 1.1rem;
    margin-bottom: 0.8rem;
  }

  .ml-result-banner.cls-1 {
    background: var(--ml-secondary-soft);
    border-left: 4px solid var(--ml-secondary);
  }

  .ml-result-banner.cls-0 {
    background: var(--ml-navy-soft);
    border-left: 4px solid var(--ml-primary);
  }

  .ml-result-kicker {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ml-secondary);
  }

  .ml-result-banner.cls-0 .ml-result-kicker {
    color: var(--ml-primary);
  }

  .ml-result-class {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--ml-text);
    margin-top: 0.1rem;
  }

  .ml-unavailable-box {
    background: var(--ml-surface-low);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 0.8rem 0.95rem;
    margin-bottom: 0.75rem;
  }

  .ml-unavailable-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ml-text);
  }

  .ml-unavailable-tag {
    font-family: var(--ml-font-mono);
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.18rem 0.55rem;
    border-radius: 6px;
    background: #E0E2EA;
    color: var(--ml-text);
  }

  /* Streamlit widget polish */
  [data-testid="stForm"] {
    background: var(--ml-surface-white);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-lg);
    padding: 1.25rem;
  }

  [data-testid="stTextInput"] input {
    font-family: var(--ml-font-mono);
    font-variant-numeric: tabular-nums;
  }

  [data-testid="stMetric"] {
    background: var(--ml-surface-white);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 0.85rem 0.95rem;
  }

  [data-testid="stMetricValue"] {
    font-family: var(--ml-font-mono);
    font-variant-numeric: tabular-nums;
    color: var(--ml-primary);
  }

  .stButton > button,
  [data-testid="stFormSubmitButton"] > button {
    min-height: 44px;
    border-radius: 8px;
    font-weight: 600;
  }

  [data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background: var(--ml-primary);
    color: #FFFFFF;
    border: 1px solid var(--ml-primary);
  }

  [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
    background: var(--ml-primary-container);
    border-color: var(--ml-primary-container);
  }

  /* Confusion matrix summary grid */
  .ml-cm-grid {
    display: grid;
    grid-template-columns: auto 1fr 1fr;
    gap: 0.5rem;
    align-items: center;
    text-align: center;
    margin: 0.75rem 0;
  }

  .ml-cm-axis {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ml-muted);
  }

  .ml-cm-axis-row {
    text-align: right;
    padding-right: 0.35rem;
  }

  .ml-cm-cell {
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 0.8rem 0.6rem;
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
  }

  .ml-cm-tn {
    background: var(--ml-navy-soft);
    color: var(--ml-primary);
  }

  .ml-cm-tp {
    background: var(--ml-secondary-soft);
    color: var(--ml-secondary);
  }

  .ml-cm-err {
    background: var(--ml-surface-low);
    color: var(--ml-text);
  }

  .ml-cm-label {
    font-size: 0.75rem;
    font-weight: 600;
  }

  .ml-cm-val {
    font-family: var(--ml-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.35rem;
    font-weight: 700;
  }

  /* Historical test strip */
  .ml-hist-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.75rem;
  }

  .ml-hist-stat {
    background: var(--ml-surface-white);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-md);
    padding: 0.75rem 0.85rem;
  }

  .ml-hist-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--ml-muted);
  }

  .ml-hist-val {
    font-family: var(--ml-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--ml-primary);
    margin-top: 0.15rem;
  }

  /* 7-stage learning journey grid */
  .ml-stage-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1rem;
  }

  .ml-stage-card {
    background: var(--ml-surface-white);
    border: 1px solid var(--ml-border);
    border-radius: var(--ml-radius-lg);
    padding: 1.15rem;
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }

  .ml-stage-head {
    display: flex;
    align-items: center;
    gap: 0.65rem;
  }

  .ml-stage-badge {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--ml-font-mono);
    font-size: 0.85rem;
    font-weight: 700;
    flex-shrink: 0;
  }

  .ml-stage-badge.navy {
    background: var(--ml-navy-soft);
    color: var(--ml-primary);
  }

  .ml-stage-badge.teal {
    background: var(--ml-secondary-soft);
    color: var(--ml-secondary);
  }

  .ml-stage-kicker {
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--ml-secondary);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }

  .ml-stage-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--ml-text);
    line-height: 1.25;
  }

  .ml-stage-body {
    font-size: 0.88rem;
    color: var(--ml-muted);
    line-height: 1.5;
    margin: 0;
  }

  .ml-stage-code {
    overflow-wrap: anywhere;
    font-family: var(--ml-font-mono);
    font-size: 0.78rem;
    background: var(--ml-surface-low);
    color: var(--ml-primary);
    padding: 0.1rem 0.35rem;
    border-radius: 4px;
  }

  /* Chart legend */
  .ml-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--ml-text);
    margin-bottom: 0.45rem;
  }

  .ml-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
  }

  .ml-swatch {
    width: 14px;
    height: 3px;
    border-radius: 2px;
    display: inline-block;
  }

  /* Ordered steps list */
  .ml-steps {
    list-style: none;
    padding: 0;
    margin: 0.75rem 0 0 0;
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
  }

  .ml-steps li {
    display: flex;
    gap: 0.55rem;
    font-size: 0.86rem;
    color: var(--ml-muted);
    line-height: 1.45;
  }

  .ml-steps strong {
    color: var(--ml-text);
  }

  .ml-step-num {
    font-family: var(--ml-font-mono);
    font-weight: 700;
    color: var(--ml-primary);
    flex-shrink: 0;
  }

  /* Footer */
  .ml-footer {
    border-top: 1px solid var(--ml-border);
    margin-top: 2rem;
    padding-top: 0.9rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.8rem;
    color: var(--ml-muted);
  }

  /* Responsive breakpoints */
  @media (max-width: 960px) {
    .ml-stage-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }

  @media (max-width: 680px) {
    .block-container {
      padding-left: 0.85rem;
      padding-right: 0.85rem;
      padding-top: 3.25rem;
    }

    .ml-stage-grid {
      grid-template-columns: 1fr;
    }

    .ml-hist-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .ml-card-header {
      flex-wrap: wrap;
    }

    .ml-cm-val {
      font-size: 1.15rem;
    }

    .ml-nav-fallback-item {
      font-size: 0.76rem;
      padding: 0.45rem 0.3rem;
    }
  }
</style>
"""

HUB_ICON_SVG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="3"/><circle cx="12" cy="4" r="1.8"/>'
    '<circle cx="19" cy="9" r="1.8"/><circle cx="17" cy="19" r="1.8"/>'
    '<circle cx="7" cy="19" r="1.8"/><circle cx="5" cy="9" r="1.8"/>'
    '<line x1="12" y1="9" x2="12" y2="5.8"/><line x1="14.7" y1="10.8" x2="17.3" y2="9.7"/>'
    '<line x1="13.8" y1="14.4" x2="15.9" y2="17.5"/><line x1="10.2" y1="14.4" x2="8.1" y2="17.5"/>'
    '<line x1="9.3" y1="10.8" x2="6.7" y2="9.7"/></svg>'
)

SHIELD_ICON_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#006A63" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 2 4 5v6c0 5.25 3.4 10.1 8 11 4.6-.9 8-5.75 8-11V5l-8-3z"/>'
    '<line x1="12" y1="8" x2="12" y2="12"/><circle cx="12" cy="15.5" r="0.6" fill="#006A63"/>'
    "</svg>"
)

KNN_DIAGRAM_SVG = """
<div style="background:#FFFFFF;border:1px solid #C3C6CE;border-radius:12px;padding:0.75rem;">
  <svg viewBox="0 0 340 138" width="100%" role="img"
       aria-label="Conceptual diagram of a query point surrounded by nearby training points">
    <circle cx="170" cy="64" r="46" fill="#EFF4FF" stroke="#346EF6"
            stroke-width="1.5" stroke-dasharray="4 3"/>
    <circle cx="144" cy="46" r="5" fill="#006A63"/>
    <circle cx="188" cy="43" r="5" fill="#006A63"/>
    <circle cx="198" cy="70" r="5" fill="#006A63"/>
    <circle cx="155" cy="86" r="5" fill="#006A63"/>
    <circle cx="136" cy="68" r="5" fill="#00152A"/>
    <circle cx="178" cy="91" r="5" fill="#00152A"/>
    <circle cx="258" cy="30" r="4.5" fill="#C3C6CE"/>
    <circle cx="278" cy="96" r="4.5" fill="#C3C6CE"/>
    <circle cx="62" cy="36" r="4.5" fill="#C3C6CE"/>
    <circle cx="78" cy="100" r="4.5" fill="#C3C6CE"/>
    <circle cx="170" cy="64" r="6.5" fill="#346EF6" stroke="#FFFFFF" stroke-width="2"/>
    <text x="170" y="128" text-anchor="middle" fill="#43474D" font-size="10.5"
          font-family="Segoe UI, system-ui, sans-serif">
      Illustration · blue query · teal class 1 · navy class 0
    </text>
  </svg>
</div>
"""


def render_html(html: str) -> None:
    """Render HTML flush-left so Markdown never treats indented lines as code blocks."""
    compact = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_theme() -> None:
    """Inject shared Stitch-aligned design CSS once per render."""
    render_html(GLOBAL_CSS)


def render_header(active_page: str, badge_text: str) -> None:
    """Render shared brand strip and three-page navigation bar."""
    render_html(
        f"""
        <div class="ml-brand-bar" role="banner">
          <div class="ml-brand-group">
            <div class="ml-brand-icon">{HUB_ICON_SVG}</div>
            <div>
              <div class="ml-brand-title">Diabetes Prediction ML Lab</div>
              <div class="ml-brand-sub">Educational ML Demo · KNN Classification</div>
            </div>
          </div>
          <span class="ml-pill">{escape(badge_text)}</span>
        </div>
        """
    )

    cols = st.columns(3)
    try:
        for col, (key, label, path) in zip(cols, NAV_ITEMS, strict=True):
            with col:
                st.page_link(path, label=label, disabled=(key == active_page), width="stretch")
    except st.errors.StreamlitAPIException:
        # Standalone execution or isolated AppTest does not register sibling pages.
        items_html = "".join(
            f'<span class="ml-nav-fallback-item{" active" if key == active_page else ""}">'
            f"{escape(label)}</span>"
            for key, label, _ in NAV_ITEMS
        )
        render_html(
            f'<nav aria-label="Primary navigation" class="ml-nav-fallback">{items_html}</nav>'
        )


def render_disclaimer_banner(title: str, body: str) -> None:
    """Render prominent educational-only non-clinical disclaimer banner."""
    render_html(
        f"""
        <div role="region" aria-label="Educational demonstration notice" class="ml-disclaimer">
          <div style="flex-shrink:0;margin-top:2px;">{SHIELD_ICON_SVG}</div>
          <div>
            <p class="ml-disclaimer-title">{escape(title)}</p>
            <p class="ml-disclaimer-text">{escape(body)}</p>
          </div>
        </div>
        """
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render consistent page title and lead description."""
    render_html(
        f'<section class="ml-hero"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></section>'
    )


def render_footer() -> None:
    """Render shared non-clinical educational footer."""
    render_html(
        """
        <footer class="ml-footer">
          <span>Diabetes Prediction ML Lab · Educational Demonstration</span>
          <span>Fictional example inputs only · Not for medical or diagnostic use</span>
        </footer>
        """
    )
