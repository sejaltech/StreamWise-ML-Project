"""
StreamWise — AI Academic Counselling
Case Study No. 114: Course Stream Recommender with MLP Classifier.
"""

import json
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src import (
    CLASS_NAMES_PATH,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    MODEL_PATH,
    OUTPUTS_DIR,
    PROJECT_ROOT,
)
from src.prediction import (
    COUNSELLING_DISCLAIMER,
    load_model_artifacts,
    predict_stream,
)

DEFAULT_MARK = 70
LOGO_PATH = PROJECT_ROOT / "assets" / "streamwise_logo.svg"

# Mirrors the slider's live value into its subject mark pill while dragging.
# Streamlit only reruns on drag release, so a server-rendered pill cannot move
# during a drag; this listens to the slider's own client-side value instead.
LIVE_MARKS_SYNC_HTML = """
<script>
(function () {
    let doc;
    try {
        doc = window.parent.document;
    } catch (error) {
        doc = document;
    }
    if (!doc || !doc.body) {
        return;
    }

    function readValue(slider) {
        const thumb = slider.querySelector('[data-testid="stSliderThumbValue"]');
        if (!thumb) {
            return null;
        }
        const text = (thumb.textContent || "").trim();
        return /^\\d+$/.test(text) ? text : null;
    }

    function sync() {
        const pills = doc.querySelectorAll(".sw-mark-pill");
        const sliders = doc.querySelectorAll('[data-testid="stSlider"]');
        const count = Math.min(pills.length, sliders.length);
        for (let i = 0; i < count; i++) {
            const value = readValue(sliders[i]);
            if (value === null) {
                continue;
            }
            const label = value + " / 100";
            if (pills[i].textContent !== label) {
                pills[i].textContent = label;
            }
        }
    }

    let pending = false;
    function schedule() {
        if (pending) {
            return;
        }
        pending = true;
        window.requestAnimationFrame(function () {
            pending = false;
            sync();
        });
    }

    new MutationObserver(schedule).observe(doc.body, {
        childList: true,
        subtree: true,
        characterData: true,
        attributes: true,
        attributeFilter: ["value", "aria-valuetext"],
    });

    const events = [
        "pointerdown", "pointermove", "pointerup", "mousedown", "mousemove",
        "mouseup", "touchstart", "touchmove", "touchend", "input", "change",
        "keydown", "keyup",
    ];
    events.forEach(function (type) {
        doc.addEventListener(type, schedule, true);
    });

    sync();
    window.setTimeout(sync, 250);
    window.setTimeout(sync, 1000);
})();
</script>
"""

st.set_page_config(
    page_title="StreamWise | AI Academic Counselling",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SUBJECT_ICONS = {
    "Mathematics": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6558D3" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="2" width="16" height="20" rx="2"/><line x1="8" y1="6" x2="16" y2="6"/>'
        '<line x1="8" y1="10" x2="10" y2="10"/><line x1="14" y1="10" x2="16" y2="10"/>'
        '<line x1="8" y1="14" x2="10" y2="14"/><line x1="14" y1="14" x2="16" y2="14"/>'
        '<line x1="8" y1="18" x2="16" y2="18"/></svg>'
    ),
    "Science": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4C7DF0" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M9 3h6"/><path d="M10 9V3"/><path d="M14 9V3"/>'
        '<path d="M6.864 18.364 10 9h4l3.136 9.364a2 2 0 0 1-1.894 2.636H8.758a2 2 0 0 1-1.894-2.636Z"/>'
        '<path d="M8.5 14h7"/></svg>'
    ),
    "English": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#8B83E8" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
        '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>'
    ),
    "Social_Studies": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#8B83E8" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/>'
        '<path d="M2 12h20"/></svg>'
    ),
    "Accountancy_Basics": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#16A68A" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>'
    ),
}

KPI_ICONS = {
    "Student Records": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#6558D3" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
    ),
    "Testing Accuracy": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#16A68A" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
    ),
    "Training Accuracy": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#4C7DF0" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 20v-6M6 20V10M18 20V4"/></svg>'
    ),
    "Weighted F1-Score": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#8B83E8" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>'
    ),
}

STREAM_THEME = {
    "Science": {
        "color": "#4C7DF0",
        "glow": "rgba(76, 125, 240, 0.14)",
        "bg": "#F2F6FF",
        "pastel": "linear-gradient(180deg, #F2F6FF 0%, #FFFFFF 52%)",
        "border": "#D6E2FB",
        "icon_svg": SUBJECT_ICONS["Science"],
    },
    "Commerce": {
        "color": "#16A68A",
        "glow": "rgba(22, 166, 138, 0.14)",
        "bg": "#F0FAF7",
        "pastel": "linear-gradient(180deg, #F0FAF7 0%, #FFFFFF 52%)",
        "border": "#CDEEE4",
        "icon_svg": SUBJECT_ICONS["Accountancy_Basics"],
    },
    "Humanities": {
        "color": "#8B83E8",
        "glow": "rgba(139, 131, 232, 0.14)",
        "bg": "#F7F4FF",
        "pastel": "linear-gradient(180deg, #F7F4FF 0%, #FFFFFF 52%)",
        "border": "#DED7FA",
        "icon_svg": SUBJECT_ICONS["English"],
    },
}

WEBSITE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --sw-bg: #F7F8FC;
    --sw-card: #FFFFFF;
    --sw-ink: #20243A;
    --sw-accent: #6558D3;
    --sw-accent-2: #8B83E8;
    --sw-accent-soft: #F1EFFC;
    --sw-accent-line: #D9D4F6;
    --sw-muted: #747B91;
    --sw-body-muted: #5D6478;
    --sw-border: #E8E9F2;
    --sw-success: #16A68A;
    --sw-radius: 16px;
    --sw-radius-sm: 12px;
    --sw-shadow-xs: 0 1px 2px rgba(32, 36, 58, 0.04);
    --sw-shadow-sm: 0 4px 16px rgba(32, 36, 58, 0.06);
    --sw-shadow-md: 0 10px 28px rgba(32, 36, 58, 0.08);
}

/* ─── Base ─── */
html {
    scroll-behavior: smooth;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background-color: var(--sw-bg);
    color: var(--sw-ink);
}

/* Desktop uses the top nav and has no sidebar. On narrow screens
   Streamlit collapses the top nav into its built-in sidebar, so keep
   that sidebar fully usable and align it with the palette. */
header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"] {
    border-radius: 8px;
    color: var(--sw-muted) !important;
    transition: background-color 0.18s ease, color 0.18s ease;
}

header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"]:hover {
    background-color: var(--sw-accent-soft);
    color: var(--sw-accent) !important;
}

section[data-testid="stSidebar"] {
    background-color: var(--sw-card);
    border-right: 1px solid var(--sw-border);
}

[data-testid="stSidebarNavLink"] {
    border-radius: 9px;
    transition: background-color 0.18s ease;
}

[data-testid="stSidebarNavLink"] p {
    font-weight: 600;
    color: var(--sw-body-muted);
}

[data-testid="stSidebarNavLink"]:hover {
    background-color: #F6F5FC;
}

[data-testid="stSidebarNavLink"]:hover p,
[data-testid="stSidebarNavLink"]:hover [data-testid="stIconMaterial"] {
    color: var(--sw-accent);
}

[data-testid="stSidebarNavLink"][aria-current="page"] {
    background-color: var(--sw-accent-soft);
}

[data-testid="stSidebarNavLink"][aria-current="page"] p,
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {
    color: var(--sw-accent) !important;
    font-weight: 700;
}

/* ─── Top navigation ─── */
header[data-testid="stHeader"] {
    position: sticky !important;
    top: 0 !important;
    z-index: 999 !important;
    background-color: rgba(255, 255, 255, 0.94) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    border-bottom: 1px solid var(--sw-border) !important;
    box-shadow: 0 1px 2px rgba(32, 36, 58, 0.03);
}

header[data-testid="stHeader"] [data-testid="stHeaderLogo"] {
    height: 30px;
}

header[data-testid="stHeader"] nav[data-testid="stTopNav"] {
    gap: 0.15rem;
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"] {
    position: relative;
    border-radius: 9px;
    padding: 0.34rem 0.72rem;
    transition: background-color 0.18s ease, color 0.18s ease;
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"] p {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--sw-body-muted);
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"] [data-testid="stIconMaterial"] {
    color: var(--sw-muted);
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"]:hover {
    background-color: #F6F5FC;
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"]:hover p,
header[data-testid="stHeader"] [data-testid="stTopNavLink"]:hover [data-testid="stIconMaterial"] {
    color: var(--sw-accent);
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] {
    background-color: var(--sw-accent-soft);
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] p,
header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {
    color: var(--sw-accent);
    font-weight: 700;
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"]::after {
    content: "";
    position: absolute;
    left: 0.72rem;
    right: 0.72rem;
    bottom: 1px;
    height: 2px;
    border-radius: 2px;
    background: var(--sw-accent);
}

/* ─── Layout ─── */
.block-container {
    max-width: 1160px;
    padding-top: 1.35rem !important;
    padding-bottom: 2.4rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* ─── Hero ─── */
.st-key-hero_section {
    background:
        radial-gradient(120% 150% at 100% 0%, rgba(139, 131, 232, 0.10) 0%, rgba(139, 131, 232, 0) 55%),
        linear-gradient(180deg, #FFFFFF 0%, #FBFAFF 100%);
    border: 1px solid var(--sw-border);
    border-radius: 20px;
    padding: 2rem 2.2rem;
    box-shadow: var(--sw-shadow-sm);
    margin-bottom: 1.35rem;
}

.sw-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--sw-accent);
    background-color: var(--sw-accent-soft);
    border: 1px solid #E4E0F8;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.85rem;
}

.st-key-hero_section .sw-hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    color: var(--sw-ink);
    line-height: 1.16;
    letter-spacing: -0.03em;
    margin: 0 0 0.75rem 0;
}

.st-key-hero_section .sw-hero-desc {
    font-size: 0.96rem;
    color: var(--sw-body-muted);
    line-height: 1.65;
    margin: 0 0 1.15rem 0;
    max-width: 36rem;
}

.st-key-hero_section .sw-hero-desc strong {
    color: var(--sw-ink);
    font-weight: 600;
}

/* ─── Buttons ─── */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    min-height: 2.45rem;
    transition: transform 0.2s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.2s ease,
                background-color 0.18s ease,
                border-color 0.18s ease !important;
}

.stButton > button[kind="primary"] {
    background: var(--sw-accent) !important;
    border: 1px solid var(--sw-accent) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(101, 88, 211, 0.24) !important;
}

.stButton > button[kind="primary"]:hover {
    background: #574BC4 !important;
    border-color: #574BC4 !important;
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(101, 88, 211, 0.28) !important;
}

.stButton > button[kind="secondary"] {
    background: var(--sw-card) !important;
    border: 1px solid var(--sw-border) !important;
    color: var(--sw-ink) !important;
}

.stButton > button[kind="secondary"]:hover {
    background: #FAF9FF !important;
    border-color: var(--sw-accent-line) !important;
    transform: translateY(-1px);
    box-shadow: var(--sw-shadow-sm) !important;
}

.stButton > button:active {
    transform: translateY(0) scale(0.99) !important;
}

.stButton > button:focus-visible,
.sw-btn-secondary:focus-visible {
    outline: 2px solid var(--sw-accent) !important;
    outline-offset: 2px !important;
}

.sw-btn-secondary {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    width: 100%;
    min-height: 2.45rem;
    padding: 0.45rem 1rem;
    border-radius: 10px;
    background-color: var(--sw-card);
    color: var(--sw-ink) !important;
    border: 1px solid var(--sw-border);
    font-weight: 600;
    font-size: 0.88rem;
    text-decoration: none !important;
    transition: transform 0.2s cubic-bezier(0.2, 0.8, 0.2, 1),
                background-color 0.18s ease,
                border-color 0.18s ease,
                box-shadow 0.2s ease;
}

.sw-btn-secondary:hover {
    background-color: #FAF9FF;
    border-color: var(--sw-accent-line);
    transform: translateY(-1px);
    box-shadow: var(--sw-shadow-sm);
}

.sw-btn-secondary .sw-arrow {
    color: var(--sw-accent);
    transition: transform 0.2s ease;
}

.sw-btn-secondary:hover .sw-arrow {
    transform: translateX(3px);
}

/* ─── KPI cards ─── */
.sw-kpi {
    background-color: var(--sw-card);
    border: 1px solid var(--sw-border);
    border-radius: var(--sw-radius-sm);
    padding: 1rem 1.1rem;
    min-height: 104px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: var(--sw-shadow-xs);
    transition: transform 0.2s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.2s ease,
                border-color 0.2s ease;
}

.sw-kpi:hover {
    transform: translateY(-2px);
    box-shadow: var(--sw-shadow-sm);
    border-color: var(--sw-accent-line);
}

.sw-kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}

.sw-kpi-icon {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background-color: var(--sw-accent-soft);
    display: flex;
    align-items: center;
    justify-content: center;
}

.sw-kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--sw-muted);
    text-transform: uppercase;
    letter-spacing: 0.055em;
}

.sw-kpi-value {
    font-size: 1.6rem;
    font-weight: 800;
    color: var(--sw-ink);
    letter-spacing: -0.02em;
    margin-top: 0.3rem;
}

/* ─── Stream pathway cards ─── */
.sw-stream-card {
    border-radius: var(--sw-radius);
    padding: 1.35rem;
    min-height: 228px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border: 1px solid var(--sw-border);
    box-shadow: var(--sw-shadow-xs);
    transition: transform 0.22s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.22s ease,
                border-color 0.22s ease;
}

.sw-stream-card:hover {
    transform: translateY(-3px);
    box-shadow: var(--sw-shadow-sm);
    border-color: var(--stream-border, var(--sw-accent-line));
}

.sw-icon-badge {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.8rem;
    transition: transform 0.22s cubic-bezier(0.2, 0.8, 0.2, 1);
}

.sw-stream-card:hover .sw-icon-badge {
    transform: translateY(-1px) scale(1.04);
}

.sw-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    margin: 0.18rem 0.22rem 0 0;
    background-color: #F2F3F8;
    color: #454C63;
    border: 1px solid #ECEDF4;
}

/* ─── Section headings ─── */
.sw-section-heading {
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--sw-ink);
    letter-spacing: -0.02em;
    margin: 1.6rem 0 0.28rem 0;
}

.sw-section-sub {
    font-size: 0.9rem;
    color: var(--sw-muted);
    line-height: 1.5;
    margin: 0 0 0.95rem 0;
}

/* ─── How it works steps ─── */
.sw-step-card {
    background-color: var(--sw-card);
    border: 1px solid var(--sw-border);
    border-radius: 14px;
    padding: 1.2rem;
    min-height: 156px;
    box-shadow: var(--sw-shadow-xs);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}

.sw-step-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--sw-shadow-sm);
    border-color: var(--sw-accent-line);
}

.sw-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    border-radius: 9px;
    background: var(--sw-accent-soft);
    color: var(--sw-accent);
    font-weight: 700;
    font-size: 0.82rem;
    margin-bottom: 0.7rem;
}

/* ─── Recommender ─── */
.sw-subject-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 0.5rem;
    margin-bottom: 0.1rem;
}

.sw-subject-name {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--sw-ink);
}

.sw-mark-pill {
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--sw-accent);
    background-color: var(--sw-accent-soft);
    border: 1px solid #E6E2F9;
    padding: 0.14rem 0.58rem;
    border-radius: 8px;
}

.stSlider [role="slider"] {
    box-shadow: 0 2px 6px rgba(101, 88, 211, 0.25);
}

[data-testid="stSliderThumbValue"] {
    display: none !important;
}

/* Zero-height client-side helper that keeps the mark pills in sync while
   dragging; keep it out of the layout flow so spacing is unchanged. */
div[data-testid="stElementContainer"]:has(> iframe[title="st.iframe"]) {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
}

[data-testid="stSliderTickBar"] p {
    font-size: 0.68rem;
    color: var(--sw-muted);
}

.sw-empty-state {
    background: linear-gradient(180deg, #FFFFFF 0%, #FBFAFF 100%);
    border: 1px dashed var(--sw-accent-line);
    border-radius: var(--sw-radius);
    padding: 2.6rem 1.8rem;
    text-align: center;
    color: var(--sw-muted);
    box-shadow: var(--sw-shadow-xs);
}

.sw-empty-state h4 {
    color: var(--sw-ink) !important;
    font-size: 1.02rem !important;
}

.sw-result-banner {
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.9rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    box-shadow: var(--sw-shadow-xs);
}

/* ─── Metrics inside results ─── */
[data-testid="stMetric"] {
    background-color: #FBFAFF;
    border: 1px solid var(--sw-border);
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
}

[data-testid="stMetricLabel"] p {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--sw-muted);
}

[data-testid="stMetricValue"] {
    font-size: 1.4rem;
    font-weight: 800;
    color: var(--sw-ink);
    letter-spacing: -0.02em;
}

/* ─── Bordered containers (analytics/about/recommender cards) ─── */
div[data-testid="stVerticalBlock"][class*="st-emotion-cache-mw6nqr"] {
    background-color: var(--sw-card);
    border: 1px solid var(--sw-border) !important;
    border-radius: 14px !important;
    padding: 1.05rem 1.15rem !important;
    gap: 0.55rem !important;
    box-shadow: var(--sw-shadow-xs);
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
}

div[data-testid="stVerticalBlock"][class*="st-emotion-cache-mw6nqr"]:hover {
    box-shadow: var(--sw-shadow-sm);
    border-color: var(--sw-accent-line) !important;
}

div[data-testid="stVerticalBlock"][class*="st-emotion-cache-mw6nqr"] h5 {
    font-size: 1rem;
    font-weight: 700;
    color: var(--sw-ink);
    letter-spacing: -0.01em;
    margin: 0;
    padding: 0 0 0.45rem 0;
}

.stApp .block-container h2 {
    font-size: 1.75rem;
    letter-spacing: -0.025em;
}

.stApp .block-container h4 {
    font-weight: 700;
    color: var(--sw-ink);
    letter-spacing: -0.01em;
    padding-bottom: 0.25rem;
}

/* ─── Expander ─── */
[data-testid="stExpander"] {
    background-color: var(--sw-card);
    border: 1px solid var(--sw-border);
    border-radius: var(--sw-radius-sm);
    box-shadow: var(--sw-shadow-xs);
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    padding: 0.75rem 1rem;
}

[data-testid="stExpander"] summary p {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--sw-ink);
}

/* ─── Charts, tables, alerts ─── */
.stVegaLiteChart svg {
    background-color: transparent !important;
}

[data-testid="stImage"] img {
    border-radius: 8px;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--sw-border);
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

[data-testid="stAlertContainer"] {
    border-radius: 10px;
}

/* ─── About: workflow, tech, disclaimer, footer ─── */
.sw-workflow-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.8rem;
    margin-top: 0.6rem;
}

.sw-workflow-step {
    background-color: var(--sw-card);
    border: 1px solid var(--sw-border);
    border-top: 3px solid var(--sw-accent);
    border-radius: 12px;
    padding: 0.95rem 1rem;
    box-shadow: var(--sw-shadow-xs);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.sw-workflow-step:hover {
    transform: translateY(-2px);
    box-shadow: var(--sw-shadow-sm);
}

.sw-workflow-badge {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--sw-accent);
    margin-bottom: 0.25rem;
}

.sw-workflow-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--sw-ink);
    margin-bottom: 0.2rem;
}

.sw-workflow-desc {
    font-size: 0.78rem;
    color: var(--sw-muted);
    line-height: 1.5;
}

.sw-tech-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.7rem;
    margin-top: 0.5rem;
}

.sw-tech-card {
    background-color: var(--sw-card);
    border: 1px solid var(--sw-border);
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
    box-shadow: var(--sw-shadow-xs);
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}

.sw-tech-card:hover {
    transform: translateY(-1px);
    border-color: var(--sw-accent-line);
    box-shadow: var(--sw-shadow-sm);
}

.sw-tech-name {
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--sw-ink);
}

.sw-tech-role {
    font-size: 0.75rem;
    color: var(--sw-muted);
    margin-top: 0.12rem;
}

.sw-disclaimer {
    background-color: var(--sw-card);
    border: 1px solid var(--sw-border);
    border-left: 3px solid var(--sw-accent);
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    font-size: 0.82rem;
    color: var(--sw-body-muted);
    line-height: 1.55;
    margin-top: 1.1rem;
    box-shadow: var(--sw-shadow-xs);
}

.sw-footer {
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--sw-border);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.8rem;
    color: var(--sw-muted);
}

.sw-chart-caption {
    font-size: 0.82rem;
    color: var(--sw-muted);
    line-height: 1.5;
    margin-top: 0.15rem;
}

/* ─── Alignment helpers ─── */
[data-testid="stHorizontalBlock"] {
    align-items: stretch;
}

[data-testid="stVerticalBlock"] {
    gap: 0.75rem;
}

/* ─── Motion ─── */
@keyframes swFadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes swFadeInUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes swFloat {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-6px); }
}

@keyframes swSubtlePulse {
    0%, 100% { opacity: 0.7; transform: scale(1); }
    50% { opacity: 0.95; transform: scale(1.03); }
}

@keyframes swDashFlow {
    to { stroke-dashoffset: -24; }
}

.sw-anim-1 { animation: swFadeInUp 0.4s cubic-bezier(0.2, 0.8, 0.2, 1) both; }
.sw-anim-2 { animation: swFadeInUp 0.48s cubic-bezier(0.2, 0.8, 0.2, 1) 0.06s both; }
.sw-anim-3 { animation: swFadeInUp 0.54s cubic-bezier(0.2, 0.8, 0.2, 1) 0.12s both; }

.sw-svg-float {
    animation: swFloat 5.5s ease-in-out infinite;
    transform-origin: center;
}

.sw-svg-flow {
    stroke-dasharray: 5 5;
    animation: swDashFlow 1.8s linear infinite;
}

.sw-svg-blob {
    animation: swSubtlePulse 6s ease-in-out infinite;
    transform-origin: center;
}

.sw-delay-1 { animation-delay: 0.04s; }
.sw-delay-2 { animation-delay: 0.1s; }
.sw-delay-3 { animation-delay: 0.16s; }
.sw-delay-4 { animation-delay: 0.22s; }
.sw-delay-5 { animation-delay: 0.28s; }

/* ─── Responsive ─── */
@media (max-width: 900px) {
    .block-container {
        padding-left: 1.35rem !important;
        padding-right: 1.35rem !important;
    }

    .sw-tech-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 4.25rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    .st-key-hero_section {
        padding: 1.4rem 1.2rem;
        border-radius: 16px;
    }

    .st-key-hero_section .sw-hero-title {
        font-size: 1.65rem;
    }

    .sw-stream-card,
    .sw-step-card,
    .sw-kpi {
        min-height: auto;
    }

    .sw-workflow-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .sw-footer {
        flex-direction: column;
        align-items: flex-start;
    }
}

@media (max-width: 480px) {
    .sw-tech-grid {
        grid-template-columns: 1fr;
    }

    .sw-workflow-grid {
        grid-template-columns: 1fr;
    }

    .st-key-hero_section .sw-hero-title {
        font-size: 1.45rem;
    }
}

/* ─── Accessibility ─── */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
"""


@st.cache_resource
def get_cached_model():
    """Load and cache the trained pipeline and class names."""
    return load_model_artifacts(MODEL_PATH, CLASS_NAMES_PATH)


@st.cache_data
def load_metrics() -> dict | None:
    """Load saved evaluation metrics JSON if available."""
    metrics_path = OUTPUTS_DIR / "evaluation_metrics.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_close_examples() -> pd.DataFrame | None:
    """Load saved close-probability examples CSV if available."""
    csv_path = OUTPUTS_DIR / "close_probability_examples.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def _init_slider_state() -> None:
    """Initialize session state keys for the five subject sliders."""
    for col in FEATURE_COLUMNS:
        if f"slider_{col}" not in st.session_state:
            st.session_state[f"slider_{col}"] = DEFAULT_MARK
    if "has_predicted" not in st.session_state:
        st.session_state["has_predicted"] = False


def _reset_marks_callback() -> None:
    """Reset all subject sliders to default marks and clear last prediction."""
    for col in FEATURE_COLUMNS:
        st.session_state[f"slider_{col}"] = DEFAULT_MARK
    st.session_state["has_predicted"] = False


def _apply_example_callback(row_dict: dict) -> None:
    """Populate sliders with a selected close-probability example."""
    for col in FEATURE_COLUMNS:
        st.session_state[f"slider_{col}"] = int(row_dict[col])
    st.session_state["has_predicted"] = True


def render_footer() -> None:
    """Render minimal website footer."""
    st.markdown(
        """
        <div class="sw-footer">
            <div><strong>StreamWise</strong> &middot; Case Study No. 114: Course Stream Recommender with MLP Classifier</div>
            <div>Counselling support tool trained on synthetic data &middot; Not a final career decision</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_home() -> None:
    """Render the student-facing EdTech Home page."""
    metrics = load_metrics()

    # Cohesive Hero Section with BOTH CTAs inside .st-key-hero_section
    with st.container(key="hero_section"):
        hero_left, hero_right = st.columns([1.28, 1], gap="large", vertical_alignment="center")
        with hero_left:
            st.markdown(
                """
                <div class="sw-eyebrow sw-anim-1">AI-Powered Academic Guidance</div>
                <h1 class="sw-hero-title sw-anim-2">Discover the Right Stream for Your Future</h1>
                <p class="sw-hero-desc sw-anim-3">
                    Explore whether <strong>Science</strong>, <strong>Commerce</strong>, or
                    <strong>Humanities</strong> aligns best with your academic strengths.
                    StreamWise pairs neural network predictions with clear counselling guidance.
                </p>
                """,
                unsafe_allow_html=True,
            )
            cta1, cta2 = st.columns([1.05, 1.15], gap="small")
            with cta1:
                if st.button(
                    "Find Your Stream",
                    type="primary",
                    icon=":material/arrow_forward:",
                    use_container_width=True,
                ):
                    st.switch_page(RECOMMENDER_PAGE)
            with cta2:
                st.markdown(
                    '<a href="#how-it-works" class="sw-btn-secondary">Explore How It Works <span class="sw-arrow">&rarr;</span></a>',
                    unsafe_allow_html=True,
                )

        with hero_right:
            st.markdown(
                """
                <div style="display:flex; justify-content:center; padding:0.25rem 0;">
                <svg width="350" height="250" viewBox="0 0 350 250" fill="none" xmlns="http://www.w3.org/2000/svg" style="max-width:100%; height:auto;">
                    <circle class="sw-svg-blob" cx="85" cy="70" r="46" fill="#ECE9FB" fill-opacity="0.55"/>
                    <circle class="sw-svg-blob" cx="272" cy="182" r="40" fill="#F1EEFC" fill-opacity="0.65"/>
                    <rect x="18" y="16" width="314" height="218" rx="24" fill="#FFFFFF" fill-opacity="0.92" stroke="#E8E9F2"/>
                    <path class="sw-svg-flow" d="M82 146 C82 118, 175 118, 175 106" stroke="#9C93EA" stroke-width="2"/>
                    <path class="sw-svg-flow" d="M175 146 L175 106" stroke="#9C93EA" stroke-width="2"/>
                    <path class="sw-svg-flow" d="M268 146 C268 118, 175 118, 175 106" stroke="#9C93EA" stroke-width="2"/>
                    <g class="sw-svg-float">
                        <circle cx="175" cy="70" r="34" fill="#F3F1FC" stroke="#D9D4F6" stroke-width="1.5"/>
                        <path d="M148 66l27-13.5L202 66l-27 13.5L148 66z" fill="#6558D3" fill-opacity="0.2" stroke="#6558D3" stroke-width="2.2" stroke-linejoin="round"/>
                        <path d="M157 73v9c5 4.2 31 4.2 36 0v-9" stroke="#6558D3" stroke-width="2.2" stroke-linecap="round"/>
                        <path d="M202 66v14" stroke="#8B83E8" stroke-width="2.2" stroke-linecap="round"/>
                    </g>
                    <rect x="38" y="146" width="84" height="62" rx="14" fill="#F2F6FF" stroke="#D6E2FB"/>
                    <text x="80" y="174" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#4C7DF0">Science</text>
                    <text x="80" y="192" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#747B91">STEM &amp; Inquiry</text>
                    <rect x="133" y="146" width="84" height="62" rx="14" fill="#F0FAF7" stroke="#CDEEE4"/>
                    <text x="175" y="174" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#16A68A">Commerce</text>
                    <text x="175" y="192" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#747B91">Finance &amp; Biz</text>
                    <rect x="228" y="146" width="84" height="62" rx="14" fill="#F7F4FF" stroke="#DED7FA"/>
                    <text x="270" y="174" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#8B83E8">Humanities</text>
                    <text x="270" y="192" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#747B91">Arts &amp; Policy</text>
                </svg>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Compact Metric Cards with Staggered Entrance & Icons
    if metrics:
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        kpis = [
            ("Student Records", f"{metrics['dataset_records']}", "sw-delay-1"),
            ("Testing Accuracy", f"{metrics['testing_accuracy'] * 100:.2f}%", "sw-delay-2"),
            ("Training Accuracy", f"{metrics['training_accuracy'] * 100:.2f}%", "sw-delay-3"),
            ("Weighted F1-Score", f"{metrics['weighted_f1']:.4f}", "sw-delay-4"),
        ]
        for col, (label, value, delay_cls) in zip([k1, k2, k3, k4], kpis):
            with col:
                st.markdown(
                    f"""
                    <div class="sw-kpi {delay_cls}">
                        <div class="sw-kpi-top">
                            <div class="sw-kpi-label">{label}</div>
                            <div class="sw-kpi-icon">{KPI_ICONS[label]}</div>
                        </div>
                        <div class="sw-kpi-value">{value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Three Visually Distinct Academic Stream Cards
    st.markdown('<div class="sw-section-heading">Academic Pathways</div>', unsafe_allow_html=True)
    st.markdown('<p class="sw-section-sub">Understand what each stream emphasizes and where it can lead.</p>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3, gap="medium")
    stream_details = [
        (
            "Science",
            "Ideal for curious problem-solvers with strong foundations in Mathematics and Science.",
            ["Engineering", "Medicine", "Data Science", "Research"],
            "sw-delay-1",
        ),
        (
            "Commerce",
            "Built for analytical thinkers excelling in Mathematics and Accountancy Basics.",
            ["Finance", "Chartered Accountancy", "Economics", "Management"],
            "sw-delay-2",
        ),
        (
            "Humanities",
            "Great for communicators and critical thinkers strong in English and Social Studies.",
            ["Law", "Public Policy", "Psychology", "Media & Design"],
            "sw-delay-3",
        ),
    ]
    for col, (name, desc, pathways, delay_cls) in zip([s1, s2, s3], stream_details):
        theme = STREAM_THEME[name]
        pills_html = "".join(f'<span class="sw-pill">{p}</span>' for p in pathways)
        with col:
            st.markdown(
                f"""
                <div class="sw-stream-card {delay_cls}" style="background:{theme['pastel']}; --stream-glow:{theme['glow']}; --stream-border:{theme['border']};">
                    <div>
                        <div class="sw-icon-badge" style="background:{theme['bg']}; border:1px solid {theme['border']};">
                            {theme['icon_svg']}
                        </div>
                        <h3 style="margin:0 0 0.45rem 0; font-size:1.15rem; color:#20243A;">{name}</h3>
                        <p style="margin:0 0 1rem 0; font-size:0.9rem; color:#5D6478; line-height:1.55;">{desc}</p>
                    </div>
                    <div>{pills_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # How It Works
    st.markdown('<div id="how-it-works" class="sw-section-heading">How It Works</div>', unsafe_allow_html=True)
    st.markdown('<p class="sw-section-sub">Three simple steps to get thoughtful, transparent stream guidance.</p>', unsafe_allow_html=True)
    h1, h2, h3 = st.columns(3, gap="medium")
    steps = [
        ("01", "Enter Your Subject Marks", "Adjust the five interactive sliders (0-100) for Mathematics, Science, English, Social Studies, and Accountancy Basics."),
        ("02", "AI Profile Analysis", "Our trained StandardScaler + MLPClassifier pipeline evaluates your academic profile across all three streams."),
        ("03", "Explore Your Recommendation", "View stream probabilities, personalized subject guidance, and close-probability alerts for counsellor review."),
    ]
    for col, (num, title, desc) in zip([h1, h2, h3], steps):
        with col:
            st.markdown(
                f"""
                <div class="sw-step-card">
                    <div class="sw-step-num">{num}</div>
                    <h4 style="margin:0 0 0.4rem 0; font-size:1rem; color:#20243A;">{title}</h4>
                    <p style="margin:0; font-size:0.87rem; color:#747B91; line-height:1.55;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(f'<div class="sw-disclaimer">{COUNSELLING_DISCLAIMER}</div>', unsafe_allow_html=True)
    render_footer()


def page_recommender() -> None:
    """Render the interactive academic assessment page."""
    _init_slider_state()
    st.markdown(
        """
        <h2 style="margin:0 0 0.25rem 0; font-weight:800; color:#20243A;">Stream Recommender</h2>
        <p style="margin:0 0 1.25rem 0; color:#747B91; font-size:0.96rem;">
            Enter your marks across five subjects to receive an MLP-powered stream recommendation and probability breakdown.
        </p>
        """,
        unsafe_allow_html=True,
    )

    try:
        pipeline, class_names = get_cached_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    close_df = load_close_examples()
    if close_df is not None and not close_df.empty:
        with st.expander("Try a Genuine Close-Probability Student Profile"):
            options = [
                f"Profile {i + 1}: Math {r.Mathematics} · Sci {r.Science} · Eng {r.English} · "
                f"Soc {r.Social_Studies} · Acc {r.Accountancy_Basics} "
                f"({r.Top_Stream} vs {r.Second_Stream}, gap {r.Probability_Gap_Pct:.2f}%)"
                for i, r in close_df.iterrows()
            ]
            selected_idx = st.selectbox(
                "Select a borderline student profile from saved model outputs:",
                options=range(len(options)),
                format_func=lambda i: options[i],
            )
            st.button(
                "Load Selected Profile",
                on_click=_apply_example_callback,
                args=(close_df.iloc[selected_idx].to_dict(),),
                icon=":material/upload:",
            )

    left_col, right_col = st.columns([1, 1.15], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Student Academic Profile")
            st.caption("Slide to set marks from 0 to 100 for each subject.")

            for col in FEATURE_COLUMNS:
                current_val = st.session_state[f"slider_{col}"]
                st.markdown(
                    f"""
                    <div class="sw-subject-row">
                        <span class="sw-subject-name">{SUBJECT_ICONS[col]} {FEATURE_DISPLAY_NAMES[col]}</span>
                        <span class="sw-mark-pill">{current_val} / 100</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.slider(
                    label=FEATURE_DISPLAY_NAMES[col],
                    min_value=0,
                    max_value=100,
                    key=f"slider_{col}",
                    label_visibility="collapsed",
                )

            components.html(LIVE_MARKS_SYNC_HTML, height=0)

            st.write("")
            b1, b2 = st.columns(2, gap="small")
            with b1:
                if st.button(
                    "Generate Recommendation",
                    type="primary",
                    use_container_width=True,
                    icon=":material/auto_awesome:",
                ):
                    st.session_state["has_predicted"] = True
            with b2:
                st.button(
                    "Reset",
                    on_click=_reset_marks_callback,
                    use_container_width=True,
                    icon=":material/restart_alt:",
                )

    with right_col:
        if not st.session_state.get("has_predicted", False):
            st.markdown(
                """
                <div class="sw-empty-state">
                    <svg class="sw-svg-float" width="116" height="92" viewBox="0 0 116 92" fill="none" xmlns="http://www.w3.org/2000/svg" style="margin-bottom:0.9rem;">
                        <rect x="8" y="10" width="100" height="72" rx="16" fill="#FFFFFF" stroke="#E8E9F2"/>
                        <circle cx="58" cy="37" r="15" fill="#F3F1FC"/>
                        <path d="M46 36l12-6 12 6-12 6-12-6z" stroke="#6558D3" stroke-width="1.8" fill="#6558D3" fill-opacity="0.16"/>
                        <rect x="27" y="60" width="17" height="10" rx="4" fill="#E3ECFB"/>
                        <rect x="49.5" y="60" width="17" height="10" rx="4" fill="#D7F1E9"/>
                        <rect x="72" y="60" width="17" height="10" rx="4" fill="#F1EEFC"/>
                    </svg>
                    <h4 style="margin:0 0 0.45rem 0; color:#20243A;">Your Stream Assessment Awaits</h4>
                    <p style="margin:0; font-size:0.9rem; line-height:1.55;">
                        Adjust the five subject sliders on the left and click <strong>Generate Recommendation</strong>
                        to view your predicted stream, probability chart, and personalized academic guidance.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            marks = {col: st.session_state[f"slider_{col}"] for col in FEATURE_COLUMNS}
            result = predict_stream(marks, pipeline=pipeline, class_names=class_names)
            rec_stream = result["recommended_stream"]
            theme = STREAM_THEME[rec_stream]

            # Compulsory st.success() preserved
            st.success(
                f"Recommended Stream: {rec_stream} ({result['top_probability_pct']:.2f}% probability)"
            )

            st.markdown(
                f"""
                <div class="sw-result-banner" style="background:{theme['bg']}; border:1px solid {theme['border']};">
                    <div style="display:flex; align-items:center; gap:0.85rem;">
                        <div class="sw-icon-badge" style="margin:0; background:#FFFFFF; border:1px solid {theme['border']};">
                            {theme['icon_svg']}
                        </div>
                        <div>
                            <div style="font-size:0.76rem; font-weight:700; color:{theme['color']}; text-transform:uppercase; letter-spacing:0.05em;">
                                Recommended Academic Pathway
                            </div>
                            <div style="font-size:1.45rem; font-weight:800; color:#20243A;">
                                {rec_stream} Stream
                            </div>
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:1.7rem; font-weight:800; color:{theme['color']};">
                            {result['top_probability_pct']:.2f}%
                        </div>
                        <div style="font-size:0.78rem; color:#747B91;">
                            Lead margin: +{result['probability_gap_pct']:.2f} pts
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result["extreme_input_warning"]:
                st.warning(result["extreme_input_warning"])

            if result["is_close_probability"]:
                st.warning(
                    f"**Close-Probability Alert:** {result['close_probability_warning']}\n\n"
                    f"Competing streams: **{result['top_stream']}** ({result['top_probability_pct']:.2f}%) "
                    f"vs **{result['second_stream']}** ({result['second_probability_pct']:.2f}%)."
                )

            with st.container(border=True):
                sorted_streams = result["sorted_streams"]
                p1, p2, p3 = st.columns(3)
                p1.metric("1st · " + sorted_streams[0][0], f"{sorted_streams[0][1]:.2f}%")
                p2.metric("2nd · " + sorted_streams[1][0], f"{sorted_streams[1][1]:.2f}%")
                p3.metric("3rd · " + sorted_streams[2][0], f"{sorted_streams[2][1]:.2f}%")

                st.markdown("##### Stream Probability Comparison (%)")
                prob_chart_df = pd.DataFrame(
                    {
                        "Stream": [s for s, _ in sorted_streams],
                        "Probability (%)": [p for _, p in sorted_streams],
                    }
                ).set_index("Stream")
                # Compulsory st.bar_chart() preserved
                st.bar_chart(prob_chart_df, color="#6558D3")

            with st.container(border=True):
                st.markdown("##### Personalized Academic Guidance")
                st.write(result["justification"])

            st.markdown(f'<div class="sw-disclaimer">{result["disclaimer"]}</div>', unsafe_allow_html=True)

    render_footer()


def page_analytics() -> None:
    """Render the Model Analytics dashboard page."""
    st.markdown(
        """
        <h2 style="margin:0 0 0.25rem 0; font-weight:800; color:#20243A;">Model Analytics</h2>
        <p style="margin:0 0 1.2rem 0; color:#747B91; font-size:0.96rem;">
            Actual evaluation metrics, visualizations, and borderline cases from the trained MLPClassifier pipeline.
        </p>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_metrics()
    if metrics is None:
        st.error("Evaluation metrics not found. Please run 'python -m src.train_model' first.")
        return

    c1, c2, c3, c4, c5 = st.columns(5, gap="small")
    kpis = [
        ("Test Accuracy", f"{metrics['testing_accuracy'] * 100:.2f}%", "sw-delay-1"),
        ("Train Accuracy", f"{metrics['training_accuracy'] * 100:.2f}%", "sw-delay-2"),
        ("5-Fold CV Mean", f"{metrics['cv_accuracy_mean'] * 100:.2f}%", "sw-delay-3"),
        ("Weighted Precision", f"{metrics['weighted_precision']:.4f}", "sw-delay-4"),
        ("Weighted F1", f"{metrics['weighted_f1']:.4f}", "sw-delay-5"),
    ]
    for col, (lbl, val, delay_cls) in zip([c1, c2, c3, c4, c5], kpis):
        with col:
            st.markdown(
                f"""
                <div class="sw-kpi {delay_cls}" style="min-height:94px;">
                    <div class="sw-kpi-label">{lbl}</div>
                    <div class="sw-kpi-value" style="font-size:1.4rem;">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True):
            st.markdown("##### Confusion Matrix (Test Set, n = 120)")
            st.image(str(OUTPUTS_DIR / "confusion_matrix.png"), use_container_width=True)
            st.markdown(
                '<p class="sw-chart-caption">Compares actual vs. predicted streams on the 120 held-out test records. '
                'Diagonal values show correct classifications; off-diagonal cells reflect overlapping borderline profiles.</p>',
                unsafe_allow_html=True,
            )
    with g2:
        with st.container(border=True):
            st.markdown("##### MLP Training Loss Curve")
            st.image(str(OUTPUTS_DIR / "training_loss_curve.png"), use_container_width=True)
            st.markdown(
                '<p class="sw-chart-caption">Cross-entropy loss across training epochs. Smooth downward convergence '
                'with early stopping at 59 iterations indicates stable optimization without overfitting.</p>',
                unsafe_allow_html=True,
            )

    g3, g4 = st.columns(2, gap="medium")
    with g3:
        with st.container(border=True):
            st.markdown("##### Dataset Stream Distribution (n = 600)")
            st.image(str(OUTPUTS_DIR / "stream_distribution.png"), use_container_width=True)
            st.markdown(
                '<p class="sw-chart-caption">Balanced synthetic dataset containing 200 student records for each '
                'stream (Science, Commerce, Humanities).</p>',
                unsafe_allow_html=True,
            )
    with g4:
        with st.container(border=True):
            st.markdown("##### Subject-wise Marks Comparison")
            st.image(str(OUTPUTS_DIR / "subject_marks_comparison.png"), use_container_width=True)
            st.markdown(
                '<p class="sw-chart-caption">Mean subject scores across the three streams, illustrating domain '
                'patterns alongside realistic multi-subject overlap.</p>',
                unsafe_allow_html=True,
            )

    g5, g6 = st.columns(2, gap="medium")
    with g5:
        with st.container(border=True):
            st.markdown("##### Subject Correlation Heatmap")
            st.image(str(OUTPUTS_DIR / "correlation_heatmap.png"), use_container_width=True)
            st.markdown(
                '<p class="sw-chart-caption">Pairwise linear correlations across the five input subjects.</p>',
                unsafe_allow_html=True,
            )
    with g6:
        with st.container(border=True):
            st.markdown("##### Per-Class Classification Metrics")
            report = metrics.get("classification_report", {})
            rows = []
            for cls in ["Science", "Commerce", "Humanities"]:
                if cls in report:
                    r = report[cls]
                    rows.append(
                        {
                            "Stream": cls,
                            "Precision": round(r["precision"], 4),
                            "Recall": round(r["recall"], 4),
                            "F1-Score": round(r["f1-score"], 4),
                            "Support": int(r["support"]),
                        }
                    )
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown(
                '<p class="sw-chart-caption">Precision, recall, and F1-score evaluated on the 120 stratified test samples '
                '(40 records per stream).</p>',
                unsafe_allow_html=True,
            )

    close_df = load_close_examples()
    if close_df is not None and not close_df.empty:
        with st.container(border=True):
            st.markdown("##### Genuine Close-Probability Examples (Gap <= 10 Percentage Points)")
            st.dataframe(close_df, use_container_width=True, hide_index=True)

    render_footer()


def page_about() -> None:
    """Render the redesigned informational About page."""
    metrics = load_metrics()

    st.markdown(
        """
        <div class="st-key-hero_section" style="padding:1.8rem 2.1rem; margin-bottom:1.35rem;">
            <div class="sw-eyebrow sw-anim-1">Case Study No. 114 &bull; Module IX (CO5)</div>
            <h2 class="sw-anim-2" style="margin:0 0 0.5rem 0; font-size:1.85rem; font-weight:800; color:#20243A;">
                About StreamWise &amp; Its Machine Learning Design
            </h2>
            <p class="sw-anim-3" style="margin:0; color:#5D6478; font-size:0.97rem; line-height:1.6;">
                An academic decision-support platform combining a Scikit-learn Multi-Layer Perceptron
                pipeline with transparent probability reporting for school counselling.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("##### Project Overview & Problem Statement")
            st.write(
                "A school counselling centre needs an accessible support tool to suggest "
                "**Science**, **Commerce**, or **Humanities** from a student's marks in "
                "Mathematics, Science, English, Social Studies, and Accountancy Basics—while "
                "highlighting borderline profiles that warrant deeper counsellor discussion."
            )
    with c2:
        with st.container(border=True):
            st.markdown("##### Key Objectives")
            st.markdown(
                "- Generate a balanced, reproducible 600-record synthetic dataset.\n"
                "- Train a leak-free `StandardScaler` + `MLPClassifier` pipeline.\n"
                "- Report predicted stream probabilities and flag close-probability cases (<= 10 pts).\n"
                "- Deliver descriptive subject guidance that supports human counsellors."
            )

    st.markdown('<div class="sw-section-heading">Machine Learning Workflow</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sw-workflow-grid">
            <div class="sw-workflow-step sw-delay-1">
                <div class="sw-workflow-badge">Step 01</div>
                <div class="sw-workflow-title">Synthetic Data</div>
                <div class="sw-workflow-desc">600 records across 3 streams with ~18% overlapping profiles.</div>
            </div>
            <div class="sw-workflow-step sw-delay-2">
                <div class="sw-workflow-badge">Step 02</div>
                <div class="sw-workflow-title">80:20 Split</div>
                <div class="sw-workflow-desc">Stratified split: 480 training and 120 held-out test records.</div>
            </div>
            <div class="sw-workflow-step sw-delay-3">
                <div class="sw-workflow-badge">Step 03</div>
                <div class="sw-workflow-title">StandardScaler</div>
                <div class="sw-workflow-desc">Zero-mean, unit-variance scaling fitted only on training data.</div>
            </div>
            <div class="sw-workflow-step sw-delay-4">
                <div class="sw-workflow-badge">Step 04</div>
                <div class="sw-workflow-title">MLPClassifier</div>
                <div class="sw-workflow-desc">(64, 32) ReLU layers trained with Adam &amp; early stopping.</div>
            </div>
            <div class="sw-workflow-step sw-delay-5">
                <div class="sw-workflow-badge">Step 05</div>
                <div class="sw-workflow-title">Joblib Export</div>
                <div class="sw-workflow-desc">Serialized pipeline &amp; class labels loaded at app startup.</div>
            </div>
            <div class="sw-workflow-step sw-delay-5">
                <div class="sw-workflow-badge">Step 06</div>
                <div class="sw-workflow-title">StreamWise UI</div>
                <div class="sw-workflow-desc">Interactive assessment, probability chart &amp; guidance.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    a1, a2 = st.columns([1.15, 1], gap="medium")
    with a1:
        with st.container(border=True):
            st.markdown("##### Neural Network Architecture (MLPClassifier)")
            st.markdown(
                """
                <div style="display:flex; justify-content:center; padding:0.4rem 0;">
                <svg width="460" height="190" viewBox="0 0 460 190" fill="none" xmlns="http://www.w3.org/2000/svg" style="max-width:100%; height:auto;">
                    <rect x="4" y="4" width="452" height="182" rx="14" fill="#F7F8FC" stroke="#E8E9F2"/>
                    <g stroke="#DDE1EC" stroke-width="1">
                        <line class="sw-svg-flow" x1="75" y1="35" x2="180" y2="42"/><line class="sw-svg-flow" x1="75" y1="35" x2="180" y2="76"/>
                        <line class="sw-svg-flow" x1="75" y1="65" x2="180" y2="42"/><line class="sw-svg-flow" x1="75" y1="65" x2="180" y2="110"/>
                        <line class="sw-svg-flow" x1="75" y1="95" x2="180" y2="76"/><line class="sw-svg-flow" x1="75" y1="95" x2="180" y2="144"/>
                        <line class="sw-svg-flow" x1="75" y1="125" x2="180" y2="110"/><line class="sw-svg-flow" x1="75" y1="125" x2="180" y2="144"/>
                        <line class="sw-svg-flow" x1="75" y1="155" x2="180" y2="110"/><line class="sw-svg-flow" x1="75" y1="155" x2="180" y2="144"/>
                        <line class="sw-svg-flow" x1="180" y1="42" x2="285" y2="55"/><line class="sw-svg-flow" x1="180" y1="76" x2="285" y2="95"/>
                        <line class="sw-svg-flow" x1="180" y1="110" x2="285" y2="95"/><line class="sw-svg-flow" x1="180" y1="144" x2="285" y2="135"/>
                        <line class="sw-svg-flow" x1="285" y1="55" x2="385" y2="55"/><line class="sw-svg-flow" x1="285" y1="95" x2="385" y2="95"/>
                        <line class="sw-svg-flow" x1="285" y1="135" x2="385" y2="135"/><line class="sw-svg-flow" x1="285" y1="95" x2="385" y2="55"/>
                        <line class="sw-svg-flow" x1="285" y1="95" x2="385" y2="135"/>
                    </g>
                    <circle cx="75" cy="35" r="8" fill="#F3F1FC" stroke="#6558D3" stroke-width="1.8"/>
                    <circle cx="75" cy="65" r="8" fill="#F3F1FC" stroke="#6558D3" stroke-width="1.8"/>
                    <circle cx="75" cy="95" r="8" fill="#F3F1FC" stroke="#6558D3" stroke-width="1.8"/>
                    <circle cx="75" cy="125" r="8" fill="#F3F1FC" stroke="#6558D3" stroke-width="1.8"/>
                    <circle cx="75" cy="155" r="8" fill="#F3F1FC" stroke="#6558D3" stroke-width="1.8"/>
                    <text x="75" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#5D6478">Input (5)</text>
                    <circle cx="180" cy="42" r="9" fill="#ECE9FB" stroke="#554BC2" stroke-width="1.8"/>
                    <circle cx="180" cy="76" r="9" fill="#ECE9FB" stroke="#554BC2" stroke-width="1.8"/>
                    <circle cx="180" cy="110" r="9" fill="#ECE9FB" stroke="#554BC2" stroke-width="1.8"/>
                    <circle cx="180" cy="144" r="9" fill="#ECE9FB" stroke="#554BC2" stroke-width="1.8"/>
                    <text x="180" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#5D6478">Dense 64 (ReLU)</text>
                    <circle cx="285" cy="55" r="9" fill="#F1EEFC" stroke="#8B83E8" stroke-width="1.8"/>
                    <circle cx="285" cy="95" r="9" fill="#F1EEFC" stroke="#8B83E8" stroke-width="1.8"/>
                    <circle cx="285" cy="135" r="9" fill="#F1EEFC" stroke="#8B83E8" stroke-width="1.8"/>
                    <text x="285" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#5D6478">Dense 32 (ReLU)</text>
                    <circle cx="385" cy="55" r="10" fill="#F2F6FF" stroke="#4C7DF0" stroke-width="2"/>
                    <circle cx="385" cy="95" r="10" fill="#F0FAF7" stroke="#16A68A" stroke-width="2"/>
                    <circle cx="385" cy="135" r="10" fill="#F7F4FF" stroke="#8B83E8" stroke-width="2"/>
                    <text x="415" y="59" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#4C7DF0">Sci</text>
                    <text x="415" y="99" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#16A68A">Com</text>
                    <text x="415" y="139" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#8B83E8">Hum</text>
                    <text x="385" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#5D6478">Softmax (3)</text>
                </svg>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with a2:
        with st.container(border=True):
            st.markdown("##### Dataset Methodology & Limitations")
            st.markdown(
                "- **Synthetic Profiles:** 600 records (200 per stream) with ~18% overlapping borderline profiles.\n"
                "- **Limitations:** Not validated on real student longitudinal outcomes; excludes personal interests and aptitude tests.\n"
                "- **Heuristic Alert:** 10-percentage-point close-probability threshold is a configurable project heuristic."
            )
            if metrics:
                st.caption(
                    f"Saved Pipeline: {metrics['train_records']} train / {metrics['test_records']} test · "
                    f"Test Accuracy {metrics['testing_accuracy'] * 100:.2f}%."
                )

    st.markdown('<div class="sw-section-heading">Technology Stack</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sw-tech-grid">
            <div class="sw-tech-card"><div class="sw-tech-name">Python 3.14</div><div class="sw-tech-role">Core Language</div></div>
            <div class="sw-tech-card"><div class="sw-tech-name">Scikit-learn</div><div class="sw-tech-role">Pipeline &amp; MLPClassifier</div></div>
            <div class="sw-tech-card"><div class="sw-tech-name">NumPy &amp; Pandas</div><div class="sw-tech-role">Data Processing</div></div>
            <div class="sw-tech-card"><div class="sw-tech-name">Matplotlib &amp; Seaborn</div><div class="sw-tech-role">Model Diagnostics</div></div>
            <div class="sw-tech-card"><div class="sw-tech-name">Joblib</div><div class="sw-tech-role">Model Serialization</div></div>
            <div class="sw-tech-card"><div class="sw-tech-name">Streamlit &amp; Pytest</div><div class="sw-tech-role">Web UI &amp; QA Testing</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="sw-disclaimer">{COUNSELLING_DISCLAIMER}</div>', unsafe_allow_html=True)
    render_footer()


HOME_PAGE = st.Page(page_home, title="Home", icon=":material/home:", default=True)
RECOMMENDER_PAGE = st.Page(page_recommender, title="Stream Recommender", icon=":material/auto_awesome:")
ANALYTICS_PAGE = st.Page(page_analytics, title="Model Analytics", icon=":material/analytics:")
ABOUT_PAGE = st.Page(page_about, title="About", icon=":material/info:")


def main() -> None:
    """Configure horizontal top navigation and render active page."""
    st.markdown(WEBSITE_CSS, unsafe_allow_html=True)
    if LOGO_PATH.exists():
        st.logo(str(LOGO_PATH), size="large")
    pg = st.navigation(
        [HOME_PAGE, RECOMMENDER_PAGE, ANALYTICS_PAGE, ABOUT_PAGE],
        position="top",
    )
    pg.run()


if __name__ == "__main__":
    main()
