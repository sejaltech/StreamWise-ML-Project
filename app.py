"""
StreamWise — AI Academic Counselling
Case Study No. 114: Course Stream Recommender with MLP Classifier.
"""

import json
import pandas as pd
import streamlit as st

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

st.set_page_config(
    page_title="StreamWise | AI Academic Counselling",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SUBJECT_ICONS = {
    "Mathematics": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6366F1" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="2" width="16" height="20" rx="2"/><line x1="8" y1="6" x2="16" y2="6"/>'
        '<line x1="8" y1="10" x2="10" y2="10"/><line x1="14" y1="10" x2="16" y2="10"/>'
        '<line x1="8" y1="14" x2="10" y2="14"/><line x1="14" y1="14" x2="16" y2="14"/>'
        '<line x1="8" y1="18" x2="16" y2="18"/></svg>'
    ),
    "Science": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M9 3h6"/><path d="M10 9V3"/><path d="M14 9V3"/>'
        '<path d="M6.864 18.364 10 9h4l3.136 9.364a2 2 0 0 1-1.894 2.636H8.758a2 2 0 0 1-1.894-2.636Z"/>'
        '<path d="M8.5 14h7"/></svg>'
    ),
    "English": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
        '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>'
    ),
    "Social_Studies": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/>'
        '<path d="M2 12h20"/></svg>'
    ),
    "Accountancy_Basics": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#059669" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>'
    ),
}

KPI_ICONS = {
    "Student Records": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#6366F1" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
    ),
    "Testing Accuracy": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#059669" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
    ),
    "Training Accuracy": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 20v-6M6 20V10M18 20V4"/></svg>'
    ),
    "Weighted F1-Score": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>'
    ),
}

STREAM_THEME = {
    "Science": {
        "color": "#2563EB",
        "glow": "rgba(37, 99, 235, 0.14)",
        "bg": "#EFF6FF",
        "pastel": "linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 52%)",
        "border": "#BFDBFE",
        "icon_svg": SUBJECT_ICONS["Science"],
    },
    "Commerce": {
        "color": "#059669",
        "glow": "rgba(5, 150, 105, 0.14)",
        "bg": "#ECFDF5",
        "pastel": "linear-gradient(180deg, #ECFDF5 0%, #FFFFFF 52%)",
        "border": "#A7F3D0",
        "icon_svg": SUBJECT_ICONS["Accountancy_Basics"],
    },
    "Humanities": {
        "color": "#7C3AED",
        "glow": "rgba(124, 58, 237, 0.14)",
        "bg": "#F5F3FF",
        "pastel": "linear-gradient(180deg, #F5F3FF 0%, #FFFFFF 52%)",
        "border": "#DDD6FE",
        "icon_svg": SUBJECT_ICONS["English"],
    },
}

WEBSITE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ─── Keyframe Animations ─── */
@keyframes swFadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes swFadeInUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes swSlideIn {
    from { opacity: 0; transform: translateX(-12px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes swFloat {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-7px); }
}

@keyframes swGradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes swSubtlePulse {
    0%, 100% { opacity: 0.72; transform: scale(1); }
    50% { opacity: 1; transform: scale(1.04); }
}

@keyframes swDashFlow {
    to { stroke-dashoffset: -24; }
}

html {
    scroll-behavior: smooth;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background-color: #F8F9FC;
    color: #111827;
}

/* Remove sidebar completely */
section[data-testid="stSidebar"],
button[data-testid="stSidebarCollapsedControl"],
div[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

/* Sticky Glassmorphism Top Navbar */
header[data-testid="stHeader"] {
    position: sticky !important;
    top: 0 !important;
    z-index: 999 !important;
    background-color: rgba(255, 255, 255, 0.86) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    border-bottom: 1px solid rgba(229, 231, 235, 0.85) !important;
    transition: background-color 0.25s ease, box-shadow 0.25s ease;
}

header[data-testid="stHeader"] a,
header[data-testid="stHeader"] button {
    position: relative;
    transition: color 0.22s ease, background-color 0.22s ease !important;
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"]::after {
    content: "";
    position: absolute;
    left: 10%;
    right: 10%;
    bottom: 2px;
    height: 2px;
    background: linear-gradient(90deg, #6366F1, #8B5CF6);
    transform: scaleX(0);
    transform-origin: center;
    transition: transform 0.24s cubic-bezier(0.2, 0.8, 0.2, 1);
    border-radius: 2px;
}

header[data-testid="stHeader"] [data-testid="stTopNavLink"]:hover::after {
    transform: scaleX(1);
}

.block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1180px;
}

/* Unified Cohesive Hero Container */
.st-key-hero_section {
    background: linear-gradient(125deg, #FFFFFF 0%, #F5F3FF 45%, #EEF2FF 78%, #FFFFFF 100%);
    background-size: 220% 220%;
    animation: swGradientShift 14s ease infinite;
    border: 1px solid rgba(199, 210, 254, 0.65);
    border-radius: 24px;
    padding: 2.2rem 2.4rem;
    box-shadow: 0 12px 34px rgba(99, 102, 241, 0.08), 0 2px 8px rgba(17, 24, 39, 0.03);
    margin-bottom: 1.5rem;
}

.sw-anim-1 { animation: swFadeInUp 0.45s cubic-bezier(0.2, 0.8, 0.2, 1) both; }
.sw-anim-2 { animation: swFadeInUp 0.55s cubic-bezier(0.2, 0.8, 0.2, 1) 0.08s both; }
.sw-anim-3 { animation: swFadeInUp 0.6s cubic-bezier(0.2, 0.8, 0.2, 1) 0.16s both; }
.sw-anim-4 { animation: swFadeInUp 0.65s cubic-bezier(0.2, 0.8, 0.2, 1) 0.24s both; }

.sw-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #4F46E5;
    background-color: rgba(224, 231, 255, 0.85);
    border: 1px solid rgba(199, 210, 254, 0.8);
    padding: 0.34rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.95rem;
}

.sw-hero-title {
    font-size: 2.35rem;
    font-weight: 800;
    color: #111827;
    line-height: 1.15;
    letter-spacing: -0.025em;
    margin: 0 0 0.85rem 0;
}

.sw-hero-desc {
    font-size: 1.02rem;
    color: #4B5563;
    line-height: 1.65;
    margin: 0 0 1.25rem 0;
}

/* Button Micro-Interactions */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.22s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.22s cubic-bezier(0.2, 0.8, 0.2, 1),
                background-color 0.22s ease,
                border-color 0.22s ease !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #7C3AED 100%) !important;
    border: none !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.28) !important;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(99, 102, 241, 0.36) !important;
}

.stButton > button[kind="secondary"]:hover {
    transform: translateY(-1px);
    border-color: #C7D2FE !important;
    box-shadow: 0 4px 12px rgba(17, 24, 39, 0.06) !important;
}

.stButton > button:active {
    transform: translateY(0) scale(0.99) !important;
}

.stButton > button:focus-visible,
.sw-btn-secondary:focus-visible {
    outline: 2px solid #6366F1 !important;
    outline-offset: 2px !important;
}

.sw-btn-secondary {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.45rem;
    width: 100%;
    min-height: 2.45rem;
    padding: 0.45rem 1rem;
    border-radius: 10px;
    background-color: rgba(255, 255, 255, 0.92);
    color: #4F46E5 !important;
    border: 1px solid #C7D2FE;
    font-weight: 600;
    font-size: 0.9rem;
    text-decoration: none !important;
    transition: transform 0.22s cubic-bezier(0.2, 0.8, 0.2, 1),
                background-color 0.22s ease,
                box-shadow 0.22s ease;
}

.sw-btn-secondary:hover {
    background-color: #EEF2FF;
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.14);
}

.sw-btn-secondary .sw-arrow {
    transition: transform 0.22s ease;
}

.sw-btn-secondary:hover .sw-arrow {
    transform: translateX(3px);
}

/* SVG Animations */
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

/* KPI Strip with Staggered Entrance */
.sw-kpi {
    background-color: #FFFFFF;
    border: 1px solid #EEF2F7;
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    min-height: 110px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 4px 14px rgba(17, 24, 39, 0.04);
    transition: transform 0.24s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.24s ease,
                border-color 0.24s ease;
    animation: swFadeInUp 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

.sw-kpi:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 24px rgba(99, 102, 241, 0.09);
    border-color: #E0E7FF;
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
    background-color: #F8FAFC;
    display: flex;
    align-items: center;
    justify-content: center;
}

.sw-kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.sw-kpi-value {
    font-size: 1.72rem;
    font-weight: 800;
    color: #111827;
    margin-top: 0.35rem;
}

.sw-delay-1 { animation-delay: 0.05s; }
.sw-delay-2 { animation-delay: 0.12s; }
.sw-delay-3 { animation-delay: 0.19s; }
.sw-delay-4 { animation-delay: 0.26s; }
.sw-delay-5 { animation-delay: 0.33s; }

/* Stream Cards */
.sw-stream-card {
    border-radius: 18px;
    padding: 1.5rem;
    min-height: 262px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border: 1px solid #E5E7EB;
    box-shadow: 0 6px 20px rgba(17, 24, 39, 0.04);
    transition: transform 0.25s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.25s ease,
                border-color 0.25s ease;
    animation: swFadeInUp 0.55s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

.sw-stream-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 14px 30px var(--stream-glow, rgba(99, 102, 241, 0.14));
    border-color: var(--stream-border, #C7D2FE);
}

.sw-icon-badge {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.9rem;
    transition: transform 0.25s cubic-bezier(0.2, 0.8, 0.2, 1);
}

.sw-stream-card:hover .sw-icon-badge {
    transform: translateY(-2px) scale(1.06);
}

.sw-pill {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    margin: 0.2rem 0.25rem 0 0;
    background-color: #F1F5F9;
    color: #334155;
    transition: background-color 0.2s ease;
}

.sw-stream-card:hover .sw-pill {
    background-color: #E2E8F0;
}

/* How It Works */
.sw-step-card {
    background-color: #FFFFFF;
    border: 1px solid #EEF2F7;
    border-radius: 16px;
    padding: 1.4rem;
    min-height: 170px;
    box-shadow: 0 4px 16px rgba(17, 24, 39, 0.04);
    transition: transform 0.22s ease, box-shadow 0.22s ease;
}

.sw-step-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 24px rgba(99, 102, 241, 0.08);
}

.sw-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #6366F1, #8B5CF6);
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.86rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 4px 10px rgba(99, 102, 241, 0.24);
}

/* Section Headers */
.sw-section-heading {
    font-size: 1.38rem;
    font-weight: 700;
    color: #111827;
    margin: 1.75rem 0 0.35rem 0;
}

.sw-section-sub {
    font-size: 0.94rem;
    color: #64748B;
    margin: 0 0 1rem 0;
}

/* Recommender */
.sw-subject-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 0.45rem;
    margin-bottom: 0.12rem;
}

.sw-subject-name {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.92rem;
    font-weight: 600;
    color: #111827;
}

.sw-mark-pill {
    font-size: 0.8rem;
    font-weight: 700;
    color: #4F46E5;
    background-color: #EEF2FF;
    padding: 0.16rem 0.62rem;
    border-radius: 999px;
    transition: background-color 0.2s ease;
}

.sw-empty-state {
    background: linear-gradient(180deg, #FFFFFF 0%, #F5F3FF 100%);
    border: 1px dashed #C7D2FE;
    border-radius: 18px;
    padding: 2.8rem 1.8rem;
    text-align: center;
    color: #64748B;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.06);
    animation: swFadeIn 0.45s ease both;
}

.sw-result-banner {
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    box-shadow: 0 6px 18px rgba(17, 24, 39, 0.05);
    animation: swFadeInUp 0.4s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

/* Analytics & About Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
    border-color: #E5E7EB !important;
    background-color: #FFFFFF;
    transition: box-shadow 0.24s ease, border-color 0.24s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 8px 22px rgba(17, 24, 39, 0.05);
}

/* Workflow responsive grid */
.sw-workflow-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 0.9rem;
    margin-top: 0.75rem;
}

.sw-workflow-step {
    background-color: #FFFFFF;
    border: 1px solid #EEF2F7;
    border-radius: 14px;
    padding: 1rem;
    box-shadow: 0 3px 12px rgba(17, 24, 39, 0.04);
    border-top: 3px solid #6366F1;
    transition: transform 0.22s ease, box-shadow 0.22s ease;
    animation: swFadeInUp 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

.sw-workflow-step:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 22px rgba(99, 102, 241, 0.1);
}

.sw-workflow-badge {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6366F1;
    margin-bottom: 0.3rem;
}

.sw-workflow-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #111827;
    margin-bottom: 0.25rem;
}

.sw-workflow-desc {
    font-size: 0.8rem;
    color: #64748B;
    line-height: 1.45;
}

/* Tech stack chips */
.sw-tech-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.75rem;
    margin-top: 0.5rem;
}

.sw-tech-card {
    background-color: #FFFFFF;
    border: 1px solid #EEF2F7;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    box-shadow: 0 2px 10px rgba(17, 24, 39, 0.035);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.sw-tech-card:hover {
    transform: translateY(-2px);
    border-color: #C7D2FE;
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.08);
}

.sw-tech-name {
    font-size: 0.88rem;
    font-weight: 700;
    color: #111827;
}

.sw-tech-role {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.15rem;
}

.sw-disclaimer {
    background-color: #FFFFFF;
    border-left: 4px solid #6366F1;
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    font-size: 0.84rem;
    color: #475569;
    line-height: 1.55;
    margin-top: 1.25rem;
    box-shadow: 0 2px 10px rgba(17, 24, 39, 0.03);
}

.sw-footer {
    margin-top: 2.2rem;
    padding-top: 1.1rem;
    border-top: 1px solid #E5E7EB;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.82rem;
    color: #64748B;
}

.sw-chart-caption {
    font-size: 0.84rem;
    color: #64748B;
    line-height: 1.5;
    margin-top: 0.4rem;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .st-key-hero_section {
        padding: 1.4rem 1.2rem;
        border-radius: 18px;
    }
    .sw-hero-title {
        font-size: 1.75rem;
    }
    .sw-stream-card,
    .sw-step-card,
    .sw-kpi {
        min-height: auto;
    }
}

/* Accessibility: Respect reduced motion */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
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
            st.html(
                """
                <div style="display:flex; justify-content:center; padding:0.25rem 0;">
                <svg width="350" height="250" viewBox="0 0 350 250" fill="none" xmlns="http://www.w3.org/2000/svg" style="max-width:100%; height:auto;">
                    <circle class="sw-svg-blob" cx="85" cy="70" r="46" fill="#E0E7FF" fill-opacity="0.55"/>
                    <circle class="sw-svg-blob" cx="272" cy="182" r="40" fill="#EDE9FE" fill-opacity="0.65"/>
                    <rect x="18" y="16" width="314" height="218" rx="24" fill="#FFFFFF" fill-opacity="0.92" stroke="#E5E7EB"/>
                    <path class="sw-svg-flow" d="M82 146 C82 118, 175 118, 175 106" stroke="#818CF8" stroke-width="2"/>
                    <path class="sw-svg-flow" d="M175 146 L175 106" stroke="#818CF8" stroke-width="2"/>
                    <path class="sw-svg-flow" d="M268 146 C268 118, 175 118, 175 106" stroke="#818CF8" stroke-width="2"/>
                    <g class="sw-svg-float">
                        <circle cx="175" cy="70" r="34" fill="#EEF2FF" stroke="#C7D2FE" stroke-width="1.5"/>
                        <path d="M148 66l27-13.5L202 66l-27 13.5L148 66z" fill="#6366F1" fill-opacity="0.2" stroke="#6366F1" stroke-width="2.2" stroke-linejoin="round"/>
                        <path d="M157 73v9c5 4.2 31 4.2 36 0v-9" stroke="#6366F1" stroke-width="2.2" stroke-linecap="round"/>
                        <path d="M202 66v14" stroke="#8B5CF6" stroke-width="2.2" stroke-linecap="round"/>
                    </g>
                    <rect x="38" y="146" width="84" height="62" rx="14" fill="#EFF6FF" stroke="#BFDBFE"/>
                    <text x="80" y="174" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#2563EB">Science</text>
                    <text x="80" y="192" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#64748B">STEM &amp; Inquiry</text>
                    <rect x="133" y="146" width="84" height="62" rx="14" fill="#ECFDF5" stroke="#A7F3D0"/>
                    <text x="175" y="174" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#059669">Commerce</text>
                    <text x="175" y="192" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#64748B">Finance &amp; Biz</text>
                    <rect x="228" y="146" width="84" height="62" rx="14" fill="#F5F3FF" stroke="#DDD6FE"/>
                    <text x="270" y="174" text-anchor="middle" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#7C3AED">Humanities</text>
                    <text x="270" y="192" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#64748B">Arts &amp; Policy</text>
                </svg>
                </div>
                """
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
                        <h3 style="margin:0 0 0.45rem 0; font-size:1.15rem; color:#111827;">{name}</h3>
                        <p style="margin:0 0 1rem 0; font-size:0.9rem; color:#4B5563; line-height:1.55;">{desc}</p>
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
                    <h4 style="margin:0 0 0.4rem 0; font-size:1rem; color:#111827;">{title}</h4>
                    <p style="margin:0; font-size:0.87rem; color:#64748B; line-height:1.55;">{desc}</p>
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
        <h2 style="margin:0 0 0.25rem 0; font-weight:800; color:#111827;">Stream Recommender</h2>
        <p style="margin:0 0 1.25rem 0; color:#64748B; font-size:0.96rem;">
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
            st.html(
                """
                <div class="sw-empty-state">
                    <svg class="sw-svg-float" width="116" height="92" viewBox="0 0 116 92" fill="none" xmlns="http://www.w3.org/2000/svg" style="margin-bottom:0.9rem;">
                        <rect x="8" y="10" width="100" height="72" rx="16" fill="#FFFFFF" stroke="#E2E8F0"/>
                        <circle cx="58" cy="37" r="15" fill="#EEF2FF"/>
                        <path d="M46 36l12-6 12 6-12 6-12-6z" stroke="#6366F1" stroke-width="1.8" fill="#6366F1" fill-opacity="0.16"/>
                        <rect x="27" y="60" width="17" height="10" rx="4" fill="#DBEAFE"/>
                        <rect x="49.5" y="60" width="17" height="10" rx="4" fill="#D1FAE5"/>
                        <rect x="72" y="60" width="17" height="10" rx="4" fill="#EDE9FE"/>
                    </svg>
                    <h4 style="margin:0 0 0.45rem 0; color:#111827;">Your Stream Assessment Awaits</h4>
                    <p style="margin:0; font-size:0.9rem; line-height:1.55;">
                        Adjust the five subject sliders on the left and click <strong>Generate Recommendation</strong>
                        to view your predicted stream, probability chart, and personalized academic guidance.
                    </p>
                </div>
                """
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
                            <div style="font-size:1.45rem; font-weight:800; color:#111827;">
                                {rec_stream} Stream
                            </div>
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:1.7rem; font-weight:800; color:{theme['color']};">
                            {result['top_probability_pct']:.2f}%
                        </div>
                        <div style="font-size:0.78rem; color:#64748B;">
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
                st.bar_chart(prob_chart_df, color="#6366F1")

            with st.container(border=True):
                st.markdown("##### Personalized Academic Guidance")
                st.write(result["justification"])

            st.markdown(f'<div class="sw-disclaimer">{result["disclaimer"]}</div>', unsafe_allow_html=True)

    render_footer()


def page_analytics() -> None:
    """Render the Model Analytics dashboard page."""
    st.markdown(
        """
        <h2 style="margin:0 0 0.25rem 0; font-weight:800; color:#111827;">Model Analytics</h2>
        <p style="margin:0 0 1.2rem 0; color:#64748B; font-size:0.96rem;">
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
            <h2 class="sw-anim-2" style="margin:0 0 0.5rem 0; font-size:1.85rem; font-weight:800; color:#111827;">
                About StreamWise &amp; Its Machine Learning Design
            </h2>
            <p class="sw-anim-3" style="margin:0; color:#4B5563; font-size:0.97rem; line-height:1.6;">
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
            st.html(
                """
                <div style="display:flex; justify-content:center; padding:0.4rem 0;">
                <svg width="460" height="190" viewBox="0 0 460 190" fill="none" xmlns="http://www.w3.org/2000/svg" style="max-width:100%; height:auto;">
                    <rect x="4" y="4" width="452" height="182" rx="14" fill="#F8FAFC" stroke="#E2E8F0"/>
                    <g stroke="#CBD5E1" stroke-width="1">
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
                    <circle cx="75" cy="35" r="8" fill="#EEF2FF" stroke="#6366F1" stroke-width="1.8"/>
                    <circle cx="75" cy="65" r="8" fill="#EEF2FF" stroke="#6366F1" stroke-width="1.8"/>
                    <circle cx="75" cy="95" r="8" fill="#EEF2FF" stroke="#6366F1" stroke-width="1.8"/>
                    <circle cx="75" cy="125" r="8" fill="#EEF2FF" stroke="#6366F1" stroke-width="1.8"/>
                    <circle cx="75" cy="155" r="8" fill="#EEF2FF" stroke="#6366F1" stroke-width="1.8"/>
                    <text x="75" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#475569">Input (5)</text>
                    <circle cx="180" cy="42" r="9" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1.8"/>
                    <circle cx="180" cy="76" r="9" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1.8"/>
                    <circle cx="180" cy="110" r="9" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1.8"/>
                    <circle cx="180" cy="144" r="9" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1.8"/>
                    <text x="180" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#475569">Dense 64 (ReLU)</text>
                    <circle cx="285" cy="55" r="9" fill="#EDE9FE" stroke="#7C3AED" stroke-width="1.8"/>
                    <circle cx="285" cy="95" r="9" fill="#EDE9FE" stroke="#7C3AED" stroke-width="1.8"/>
                    <circle cx="285" cy="135" r="9" fill="#EDE9FE" stroke="#7C3AED" stroke-width="1.8"/>
                    <text x="285" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#475569">Dense 32 (ReLU)</text>
                    <circle cx="385" cy="55" r="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2"/>
                    <circle cx="385" cy="95" r="10" fill="#ECFDF5" stroke="#059669" stroke-width="2"/>
                    <circle cx="385" cy="135" r="10" fill="#F5F3FF" stroke="#7C3AED" stroke-width="2"/>
                    <text x="415" y="59" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#2563EB">Sci</text>
                    <text x="415" y="99" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#059669">Com</text>
                    <text x="415" y="139" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#7C3AED">Hum</text>
                    <text x="385" y="177" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#475569">Softmax (3)</text>
                </svg>
                </div>
                """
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
