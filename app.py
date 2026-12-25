"""BreatheScope Streamlit app — Soft Tactile Claymorphic UI (run: streamlit run app.py).

Styling targets Streamlit 1.38–1.44+ using stable data-testid and data-baseweb
selectors. All theme rules live in this single file with pure CSS + inline HTML/SVG
(no JS, no st.components, no external files) so it renders consistently regardless
of the browser's light/dark theme setting.
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from DataToolkit import data_cleaner, data_validator
from DataToolkit.backend import LungAnalyzer
from DataToolkit.config import COLUMN_MAPPING
from DataToolkit.exceptions import DataToolkitError
from DataToolkit.model import RACE_ETHNICITY
from entry_forms import render_entry
from model_pages import (DATA_PATH, load_model, render_model_results,
                         render_prediction_form)

st.set_page_config(
    page_title="BreatheScope",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEX = {1: "Male", 2: "Female"}
GROUPS = ["Never smoker", "Former smoker", "Current smoker"]
REQUIRED = ["age", "sex", "race_ethnicity", "smoking_group", "fev1", "fvc"]

# ---------------------------------------------------------------------------
# Fixed palette — airy mint/peach clay canvas, deep teal-slate sidebar,
# harmonious smoking-group colors across every chart
# ---------------------------------------------------------------------------
NAVY_DEEP = "#18333A"
NAVY_INK = "#162A30"
SLATE_CARD = "#F4F7F5"
SLATE_TEXT = "#456066"
TEAL_ACCENT = "#2BA69A"
GROUP_COLORS = {
    "Never smoker": "#2BA69A",   # sculpted mint-teal
    "Former smoker": "#2B5668",  # deep teal-slate
    "Current smoker": "#E59A6B", # warm peach-amber
}

# Matplotlib global styling matching the sculpted clay cards
mpl.rcParams.update({
    "figure.facecolor": SLATE_CARD,
    "axes.facecolor": SLATE_CARD,
    "savefig.facecolor": SLATE_CARD,
    "figure.dpi": 130,
    "figure.figsize": (6.4, 4.1),
    "font.family": "sans-serif",
    "font.sans-serif": ["Plus Jakarta Sans", "Outfit", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "text.color": NAVY_INK,
    "axes.labelcolor": SLATE_TEXT,
    "axes.labelsize": 9.2,
    "axes.labelweight": 600,
    "axes.labelpad": 8,
    "axes.titlecolor": NAVY_INK,
    "axes.titlesize": 12.2,
    "axes.titleweight": 700,
    "axes.titlelocation": "left",
    "axes.titlepad": 13,
    "axes.edgecolor": "#C9D8D5",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#DCE7E4",
    "grid.linestyle": "--",
    "grid.linewidth": 0.75,
    "grid.alpha": 0.9,
    "xtick.color": SLATE_TEXT,
    "ytick.color": SLATE_TEXT,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 7,
    "ytick.major.pad": 6,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D3E0DD",
    "legend.framealpha": 0.95,
    "legend.fontsize": 8.3,
    "legend.borderpad": 0.55,
    "legend.handlelength": 1.4,
})

# ---------------------------------------------------------------------------
# Single CSS block — sculpted tactile claymorphism (pure CSS, no JS)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  color-scheme: light;
  --bs-canvas-mint: #CFEAE6;
  --bs-canvas-ivory: #F7F4EF;
  --bs-canvas-peach: #F7D8C4;

  --bs-navy-1: #284C56;
  --bs-navy-2: #1D3B44;
  --bs-navy-3: #142B32;
  --bs-hero-1: #2AA69A;
  --bs-hero-2: #1F7F7A;

  --bs-card: #F4F7F5;
  --bs-card-hi: #FFFFFF;
  --bs-card-lo: #E4ECE9;

  --bs-teal-1: #34B5A8;
  --bs-teal-2: #22877E;
  --bs-mint-1: #D9F1EC;
  --bs-mint-2: #BCE3DC;
  --bs-ice-1: #E6F0F3;
  --bs-ice-2: #CFE0E6;
  --bs-sky-1: #FBE8DC;
  --bs-sky-2: #F2CEB8;
  --bs-peri-1: #DCE9F2;
  --bs-peri-2: #C2D7E6;
  --bs-gold: #E59A6B;

  --bs-ink: #162A30;
  --bs-ink-soft: #2D4A52;
  --bs-ink-muted: #567077;
  --bs-on-dark: #F3FAF8;
  --bs-on-dark-muted: #B6D1CE;

  --bs-font-display: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
  --bs-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;

  --bs-clay-shadow:
    10px 14px 26px rgba(34, 62, 68, 0.14),
    -6px -6px 16px rgba(255, 255, 255, 0.85),
    inset 1px 1px 2px rgba(255, 255, 255, 0.90);
  --bs-clay-shadow-sm:
    6px 8px 16px rgba(34, 62, 68, 0.12),
    -4px -4px 12px rgba(255, 255, 255, 0.80),
    inset 1px 1px 1px rgba(255, 255, 255, 0.82);
  --bs-clay-inset:
    inset 3px 4px 8px rgba(32, 60, 68, 0.14),
    inset -2px -3px 6px rgba(255, 255, 255, 0.88);
  --bs-ease: cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes bsClayRise {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation: none !important;
    transition: none !important;
  }
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  color-scheme: light !important;
  color: var(--bs-ink) !important;
  font-family: var(--bs-font-sans) !important;
  background-color: var(--bs-canvas-ivory) !important;
}

[data-testid="stAppViewContainer"] {
  background-image:
    radial-gradient(760px 520px at 10% 10%, rgba(162, 224, 214, 0.55), transparent 62%),
    radial-gradient(780px 540px at 94% 14%, rgba(247, 206, 179, 0.58), transparent 60%),
    radial-gradient(840px 540px at 55% 96%, rgba(196, 228, 223, 0.42), transparent 65%),
    linear-gradient(135deg, var(--bs-canvas-mint) 0%, var(--bs-canvas-ivory) 52%, var(--bs-canvas-peach) 100%) !important;
  background-attachment: fixed !important;
}

[data-testid="stMain"], .main {
  background: transparent !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
  max-width: 1240px !important;
  padding-top: 1.65rem !important;
  padding-bottom: 3rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
}

[data-testid="stHeader"] {
  background: rgba(247, 244, 239, 0.76) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border-bottom: 1px solid rgba(255, 255, 255, 0.65) !important;
}

[data-testid="stToolbar"] button,
[data-testid="stToolbar"] a,
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] button {
  color: var(--bs-navy-2) !important;
  border-radius: 12px !important;
}

[data-testid="stDecoration"] {
  background: linear-gradient(90deg, var(--bs-teal-1), var(--bs-gold), var(--bs-navy-1)) !important;
  height: 3px !important;
  opacity: 0.8 !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
  font-family: var(--bs-font-display) !important;
  color: var(--bs-ink) !important;
  letter-spacing: -0.02em !important;
  font-weight: 600 !important;
}

[data-testid="stMain"] h3 {
  font-size: 1.12rem !important;
  color: var(--bs-navy-2) !important;
  margin-top: 1.1rem !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
  color: var(--bs-ink) !important;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
  color: var(--bs-ink-muted) !important;
}

/* ---- Sculpted Teal-Slate Sidebar ---- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--bs-navy-1) 0%, var(--bs-navy-2) 56%, var(--bs-navy-3) 100%) !important;
  border-right: 1px solid rgba(255, 255, 255, 0.16) !important;
  box-shadow:
    12px 0 32px rgba(20, 43, 50, 0.24),
    inset -1px 0 0 rgba(255, 255, 255, 0.10) !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
  color: var(--bs-on-dark-muted) !important;
}

[data-testid="stSidebarContent"] {
  padding-top: 1rem !important;
  padding-left: 1rem !important;
  padding-right: 1rem !important;
}

[data-testid="stSidebar"] h2 {
  font-size: 0.72rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.14em !important;
  font-weight: 700 !important;
  color: #9ED1CC !important;
  margin-top: 1.25rem !important;
  margin-bottom: 0.55rem !important;
  padding-top: 0.95rem !important;
  border-top: 1px solid rgba(255, 255, 255, 0.12) !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: var(--bs-on-dark-muted) !important;
}

.bs-profile {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 0.25rem 0 1rem 0;
  margin-bottom: 0.75rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}

.bs-avatar {
  width: 72px;
  height: 72px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: radial-gradient(circle at 30% 25%, #47B7AC, #1F6C68 72%, #13393E 100%);
  border: 2px solid rgba(235, 250, 247, 0.36);
  box-shadow:
    0 10px 22px rgba(8, 22, 26, 0.38),
    inset 0 2px 6px rgba(255, 255, 255, 0.28);
  margin-bottom: 0.65rem;
}

.bs-profile-name {
  font-family: var(--bs-font-display);
  font-size: 1.28rem;
  font-weight: 600;
  color: var(--bs-on-dark);
  line-height: 1.1;
}

.bs-profile-sub {
  font-size: 0.72rem;
  color: #A8CAC7;
  margin-top: 0.2rem;
}

.bs-status-chip {
  margin-top: 0.62rem;
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  padding: 0.28rem 0.72rem;
  border-radius: 999px;
  font-size: 0.70rem;
  font-weight: 600;
  color: #E2F5F2;
  background: rgba(12, 30, 36, 0.45);
  border: 1px solid rgba(255, 255, 255, 0.16);
}

.bs-status-chip--custom {
  color: #FFE4D1;
  border-color: rgba(229, 154, 107, 0.55);
  background: rgba(229, 154, 107, 0.20);
}

.bs-status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #5CD6CA;
}

.bs-status-chip--custom .bs-status-dot {
  background: var(--bs-gold);
}

/* Sidebar radio navigation pills */
[data-testid="stSidebar"] [data-testid="stRadio"] > [data-testid="stWidgetLabel"] {
  display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
  display: flex !important;
  flex-direction: column !important;
  gap: 0.35rem !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
  display: flex !important;
  align-items: center !important;
  width: 100% !important;
  padding: 0.62rem 0.88rem !important;
  margin: 0 !important;
  border-radius: 14px !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  cursor: pointer !important;
  transition: all 180ms var(--bs-ease) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label p {
  font-size: 0.86rem !important;
  font-weight: 500 !important;
  color: #CFE4E1 !important;
  margin: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
  width: 8px !important;
  height: 8px !important;
  min-width: 8px !important;
  min-height: 8px !important;
  margin-right: 0.6rem !important;
  border-radius: 50% !important;
  background: rgba(182, 209, 206, 0.32) !important;
  border: none !important;
  padding: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child > div {
  display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
  background: rgba(255, 255, 255, 0.08) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(180deg, #F6FBF9 0%, #CBE8E3 100%) !important;
  border-color: rgba(255, 255, 255, 0.72) !important;
  box-shadow:
    0 8px 16px rgba(8, 22, 26, 0.30),
    inset 0 2px 2px rgba(255, 255, 255, 0.85) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p {
  color: #142B32 !important;
  font-weight: 700 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) > div:first-child {
  background: var(--bs-teal-2) !important;
}

/* Sidebar inputs */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: rgba(12, 30, 36, 0.52) !important;
  border: 1px solid rgba(255, 255, 255, 0.16) !important;
  border-radius: 12px !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] input {
  color: #F0FAF8 !important;
  -webkit-text-fill-color: #F0FAF8 !important;
}

[data-testid="stSidebar"] [data-baseweb="tag"] {
  background: linear-gradient(180deg, var(--bs-teal-1), var(--bs-teal-2)) !important;
  border: 1px solid rgba(255, 255, 255, 0.28) !important;
  border-radius: 8px !important;
}

[data-testid="stSidebar"] [data-baseweb="slider"] div[role="slider"] {
  background: #F4FAF8 !important;
  border: 2px solid var(--bs-teal-2) !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {
  color: #D7EFEA !important;
  font-variant-numeric: tabular-nums !important;
  font-size: 0.75rem !important;
}

.bs-sidebar-card {
  margin-top: 1.35rem;
  padding: 0.9rem;
  border-radius: 16px;
  background: rgba(12, 28, 34, 0.54);
  border: 1px solid rgba(255, 255, 255, 0.12);
  text-align: center;
  font-size: 0.73rem;
  line-height: 1.45;
  color: #B4D1CE;
}

.bs-sidebar-card strong {
  display: block;
  color: #F2FAF8;
  font-family: var(--bs-font-display);
  font-size: 0.86rem;
  margin-bottom: 0.2rem;
}

/* ---- Top Bar & Clay Hero Card ---- */
.bs-topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 1rem;
  animation: bsClayRise 320ms var(--bs-ease) both;
}

.bs-topbar-title {
  font-family: var(--bs-font-display);
  font-size: clamp(1.65rem, 2.3vw, 2.05rem);
  font-weight: 700;
  color: var(--bs-ink);
  letter-spacing: -0.02em;
  margin: 0;
}

.bs-topbar-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.42rem 0.95rem;
  border-radius: 999px;
  background: var(--bs-card-hi);
  color: var(--bs-ink-soft);
  font-size: 0.77rem;
  font-weight: 600;
  border: 1px solid rgba(255, 255, 255, 0.85);
  box-shadow: var(--bs-clay-shadow-sm);
}

.bs-hero {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1.25rem;
  padding: 1.55rem 1.85rem;
  margin-bottom: 1.35rem;
  border-radius: 24px;
  background:
    radial-gradient(420px 220px at 90% 18%, rgba(255, 255, 255, 0.28), transparent 65%),
    linear-gradient(135deg, var(--bs-hero-1) 0%, var(--bs-hero-2) 100%);
  border: 1px solid rgba(255, 255, 255, 0.42);
  box-shadow:
    12px 16px 30px rgba(27, 74, 72, 0.24),
    -5px -5px 14px rgba(255, 255, 255, 0.75),
    inset 0 2px 3px rgba(255, 255, 255, 0.42);
  animation: bsClayRise 380ms var(--bs-ease) both;
}

.bs-hero-copy { max-width: 64ch; }

.bs-hero-eyebrow {
  font-size: 0.69rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.14em;
  color: #DDF7F3;
  margin-bottom: 0.38rem;
}

.bs-hero-title {
  font-family: var(--bs-font-display);
  font-size: clamp(1.38rem, 2.2vw, 1.82rem);
  font-weight: 600;
  color: #FFFFFF;
  line-height: 1.18;
  margin: 0;
}

.bs-hero-sub {
  font-size: 0.90rem;
  color: #E7F7F5;
  margin: 0.42rem 0 0 0;
  line-height: 1.48;
}

.bs-hero-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.58rem 1.15rem;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.92);
  color: var(--bs-navy-2);
  font-size: 0.80rem;
  font-weight: 700;
  box-shadow: 0 8px 16px rgba(15, 48, 48, 0.22);
  white-space: nowrap;
}

/* ---- Pastel Sculpted Clay KPI Cards ---- */
.bs-clay-kpi {
  border-radius: 22px;
  padding: 1.15rem 1.25rem;
  border: 1px solid rgba(255, 255, 255, 0.82);
  box-shadow: var(--bs-clay-shadow);
  animation: bsClayRise 440ms var(--bs-ease) both;
  transition: transform 200ms var(--bs-ease);
}

.bs-clay-kpi:hover { transform: translateY(-3px); }
.bs-clay-kpi--mint { background: linear-gradient(145deg, var(--bs-mint-1), var(--bs-mint-2)); }
.bs-clay-kpi--ice  { background: linear-gradient(145deg, var(--bs-ice-1), var(--bs-ice-2)); }
.bs-clay-kpi--sky  { background: linear-gradient(145deg, var(--bs-sky-1), var(--bs-sky-2)); }
.bs-clay-kpi--peri { background: linear-gradient(145deg, var(--bs-peri-1), var(--bs-peri-2)); }

.bs-clay-icon {
  width: 42px;
  height: 42px;
  border-radius: 14px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 0.72rem;
  background: linear-gradient(145deg, #FFFFFF, #E5F0EE);
  border: 1px solid rgba(255, 255, 255, 0.92);
  box-shadow: 4px 5px 10px rgba(34, 62, 68, 0.12);
}

.bs-clay-kpi-label {
  font-size: 0.80rem;
  font-weight: 600;
  color: #26434B;
}

.bs-clay-kpi-value {
  font-family: var(--bs-font-display);
  font-size: clamp(1.65rem, 2.2vw, 2.1rem);
  font-weight: 700;
  color: #11242B;
  line-height: 1.12;
  margin-top: 0.18rem;
  font-variant-numeric: tabular-nums;
}

.bs-clay-kpi-detail {
  font-size: 0.74rem;
  color: #3B5A63;
  margin-top: 0.25rem;
  font-weight: 500;
}

/* Native st.metric (for model_pages.py) */
[data-testid="stMetric"] {
  background: linear-gradient(145deg, var(--bs-card-hi), var(--bs-ice-1)) !important;
  border: 1px solid rgba(255, 255, 255, 0.85) !important;
  border-radius: 22px !important;
  padding: 1.05rem 1.2rem !important;
  box-shadow: var(--bs-clay-shadow) !important;
}

[data-testid="stMetricLabel"] p {
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  color: #34525B !important;
}

[data-testid="stMetricValue"] {
  font-family: var(--bs-font-display) !important;
  color: #11242B !important;
  font-weight: 700 !important;
}

/* Section Label & Legend */
.bs-section-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-family: var(--bs-font-display);
  font-size: 1.04rem;
  font-weight: 600;
  color: var(--bs-ink);
  margin: 1.35rem 0 0.58rem 0;
}

.bs-section-note {
  font-family: var(--bs-font-sans);
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--bs-ink-muted);
  background: rgba(255, 255, 255, 0.75);
  padding: 0.24rem 0.72rem;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.9);
}

.bs-legend-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem 1.1rem;
  padding: 0.62rem 1rem;
  margin: 1rem 0 0.2rem 0;
  border-radius: 16px;
  background: linear-gradient(145deg, #FFFFFF, var(--bs-card));
  border: 1px solid rgba(255, 255, 255, 0.85);
  box-shadow: var(--bs-clay-shadow-sm);
  font-size: 0.80rem;
}

.bs-legend-cap {
  font-size: 0.69rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  color: var(--bs-ink-muted);
}

.bs-legend-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  color: var(--bs-ink);
  font-weight: 600;
}

.bs-dot {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  box-shadow: inset 0 -1px 2px rgba(0, 0, 0, 0.18);
}

/* Clay Chart Cards */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .bs-clay-marker),
[data-testid="stVerticalBlockBorderWrapper"]:has(.bs-clay-marker) {
  background: linear-gradient(155deg, #FFFFFF 0%, var(--bs-card) 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.86) !important;
  border-radius: 24px !important;
  padding: 0.9rem 1rem 0.85rem 1rem !important;
  margin-bottom: 1.05rem !important;
  box-shadow: var(--bs-clay-shadow) !important;
  animation: bsClayRise 480ms var(--bs-ease) both;
}

.bs-clay-marker { display: none; }

[data-testid="stDataFrame"] {
  background: linear-gradient(155deg, #FFFFFF 0%, var(--bs-card) 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.88) !important;
  border-radius: 20px !important;
  padding: 0.5rem !important;
  box-shadow: var(--bs-clay-shadow) !important;
  overflow: hidden !important;
}

/* Buttons */
[data-testid="stMain"] [data-testid="stButton"] > button,
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button {
  font-family: var(--bs-font-sans) !important;
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  color: var(--bs-ink) !important;
  background: linear-gradient(180deg, #FFFFFF 0%, #E5EFECE 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.92) !important;
  border-radius: 999px !important;
  padding: 0.52rem 1.25rem !important;
  box-shadow: var(--bs-clay-shadow-sm) !important;
}

[data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"],
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stMain"] [data-testid="stDownloadButton"] > button {
  background: linear-gradient(180deg, var(--bs-teal-1) 0%, var(--bs-teal-2) 100%) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(255, 255, 255, 0.45) !important;
  border-radius: 999px !important;
  padding: 0.56rem 1.35rem !important;
  box-shadow: 0 8px 18px rgba(34, 135, 126, 0.28)
