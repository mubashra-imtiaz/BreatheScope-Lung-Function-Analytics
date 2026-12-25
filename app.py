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
# Fixed palette — soft cool-slate clay canvas, deep slate-navy sidebar,
# harmonious smoking-group colors across every chart
# ---------------------------------------------------------------------------
NAVY_DEEP = "#182A3E"
NAVY_INK = "#132334"
SLATE_CARD = "#C3D2DC"
SLATE_TEXT = "#3A5066"
TEAL_ACCENT = "#4E909F"
GROUP_COLORS = {
    "Never smoker": "#5BA6A0",   # sculpted sea-sage / teal
    "Former smoker": "#2D4561",  # deep slate indigo
    "Current smoker": "#E2A63B", # warm muted gold
}

# Matplotlib global styling matching the sculpted cool-slate clay cards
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
    "axes.edgecolor": "#96AABB",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#A8BAC7",
    "grid.linestyle": "--",
    "grid.linewidth": 0.75,
    "grid.alpha": 0.75,
    "xtick.color": SLATE_TEXT,
    "ytick.color": SLATE_TEXT,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 7,
    "ytick.major.pad": 6,
    "legend.frameon": True,
    "legend.facecolor": "#D4E1E9",
    "legend.edgecolor": "#A7B9C6",
    "legend.framealpha": 0.92,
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
  --bs-canvas-top: #BFCFDB;
  --bs-canvas-mid: #ABBCC9;
  --bs-canvas-bot: #9DB1C0;

  --bs-navy-1: #2C435C;
  --bs-navy-2: #1E3247;
  --bs-navy-3: #162638;
  --bs-hero-1: #3D556E;
  --bs-hero-2: #2A3F55;

  --bs-card: #C3D2DC;
  --bs-card-hi: #D4E1E9;
  --bs-card-lo: #AEBFC9;

  --bs-teal-1: #5A9EAE;
  --bs-teal-2: #3F7D8D;
  --bs-mint-1: #9FD0CF;
  --bs-mint-2: #7FB7B8;
  --bs-ice-1: #D4E2EA;
  --bs-ice-2: #B6CAD6;
  --bs-sky-1: #D7E8F2;
  --bs-sky-2: #B5D0E0;
  --bs-peri-1: #9AA3C8;
  --bs-peri-2: #7F89B2;
  --bs-gold: #E2A63B;

  --bs-ink: #132334;
  --bs-ink-soft: #2E445A;
  --bs-ink-muted: #4C6378;
  --bs-on-dark: #F2F7FA;
  --bs-on-dark-muted: #B8C9D8;

  --bs-font-display: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
  --bs-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;

  --bs-clay-shadow:
    8px 10px 22px rgba(32, 48, 66, 0.24),
    -5px -5px 14px rgba(235, 244, 250, 0.56),
    inset 1px 1px 1px rgba(255, 255, 255, 0.52);
  --bs-clay-shadow-sm:
    5px 6px 14px rgba(32, 48, 66, 0.20),
    -3px -3px 10px rgba(235, 244, 250, 0.50),
    inset 1px 1px 1px rgba(255, 255, 255, 0.45);
  --bs-clay-inset:
    inset 3px 3px 7px rgba(30, 48, 66, 0.22),
    inset -2px -2px 6px rgba(240, 247, 252, 0.55);
  --bs-ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ---- Motion ---- */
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

/* ---- Base cool-slate matte plaster canvas ---- */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  color-scheme: light !important;
  color: var(--bs-ink) !important;
  font-family: var(--bs-font-sans) !important;
  background-color: var(--bs-canvas-mid) !important;
}

[data-testid="stAppViewContainer"] {
  background-image:
    radial-gradient(900px 560px at 16% 8%, rgba(230, 241, 248, 0.55), transparent 62%),
    radial-gradient(880px 540px at 88% 92%, rgba(92, 122, 146, 0.30), transparent 60%),
    linear-gradient(150deg, var(--bs-canvas-top) 0%, var(--bs-canvas-mid) 52%, var(--bs-canvas-bot) 100%) !important;
  background-attachment: fixed !important;
}

[data-testid="stMain"], .main {
  background: transparent !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
  max-width: 1240px !important;
  padding-top: 1.7rem !important;
  padding-bottom: 3rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
}

/* ---- Header & toolbar (kept visible & harmonious) ---- */
[data-testid="stHeader"] {
  background: rgba(177, 194, 207, 0.72) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border-bottom: 1px solid rgba(255, 255, 255, 0.32) !important;
}

[data-testid="stToolbar"] button,
[data-testid="stToolbar"] a,
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] button {
  color: var(--bs-navy-2) !important;
  border-radius: 12px !important;
}

[data-testid="stToolbar"] button:hover,
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="collapsedControl"] button:hover {
  background: rgba(255, 255, 255, 0.42) !important;
}

[data-testid="stDecoration"] {
  background: linear-gradient(90deg, var(--bs-navy-1), var(--bs-teal-1), var(--bs-peri-1)) !important;
  height: 2px !important;
  opacity: 0.75 !important;
}

/* ---- Typography defaults inside main area ---- */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
  font-family: var(--bs-font-display) !important;
  color: var(--bs-ink) !important;
  letter-spacing: -0.02em !important;
  font-weight: 600 !important;
}

[data-testid="stMain"] h1 {
  font-size: clamp(1.75rem, 2.4vw, 2.2rem) !important;
  line-height: 1.15 !important;
}

[data-testid="stMain"] h2 {
  font-size: 1.35rem !important;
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
  font-family: var(--bs-font-sans) !important;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
  color: var(--bs-ink-muted) !important;
}

/* ---- Sculpted Dark Slate-Navy Sidebar ---- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--bs-navy-1) 0%, var(--bs-navy-2) 55%, var(--bs-navy-3) 100%) !important;
  border-right: 1px solid rgba(255, 255, 255, 0.14) !important;
  box-shadow:
    12px 0 32px rgba(20, 34, 50, 0.34),
    inset -1px 0 0 rgba(255, 255, 255, 0.08) !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
  color: var(--bs-on-dark-muted) !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
  color: var(--bs-on-dark) !important;
  background: rgba(255, 255, 255, 0.10) !important;
}

[data-testid="stSidebarContent"] {
  padding-top: 1rem !important;
  padding-left: 1rem !important;
  padding-right: 1rem !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  font-family: var(--bs-font-display) !important;
  color: var(--bs-on-dark) !important;
}

[data-testid="stSidebar"] h2 {
  font-size: 0.72rem !important;
  font-family: var(--bs-font-sans) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.14em !important;
  font-weight: 700 !important;
  color: #96B2C9 !important;
  margin-top: 1.25rem !important;
  margin-bottom: 0.55rem !important;
  padding-top: 0.95rem !important;
  border-top: 1px solid rgba(255, 255, 255, 0.10) !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: var(--bs-on-dark-muted) !important;
  font-family: var(--bs-font-sans) !important;
}

/* Sidebar Brand Medallion */
.bs-profile {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 0.25rem 0 1rem 0;
  margin-bottom: 0.75rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.10);
}

.bs-avatar {
  width: 72px;
  height: 72px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: radial-gradient(circle at 30% 25%, #51708F, #23384E 70%, #172738 100%);
  border: 2px solid rgba(215, 232, 242, 0.26);
  box-shadow:
    0 10px 22px rgba(8, 16, 26, 0.45),
    inset 0 2px 6px rgba(255, 255, 255, 0.22);
  margin-bottom: 0.65rem;
}

.bs-profile-name {
  font-family: var(--bs-font-display);
  font-size: 1.28rem;
  font-weight: 600;
  color: var(--bs-on-dark);
  letter-spacing: -0.015em;
  line-height: 1.1;
}

.bs-profile-sub {
  font-size: 0.72rem;
  color: #9BB4C9;
  margin-top: 0.2rem;
  letter-spacing: 0.03em;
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
  color: #D7E8F2;
  background: rgba(15, 27, 41, 0.46);
  border: 1px solid rgba(255, 255, 255, 0.14);
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.25);
}

.bs-status-chip--custom {
  color: #FFE4A8;
  border-color: rgba(226, 166, 59, 0.48);
  background: rgba(226, 166, 59, 0.16);
}

.bs-status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #77C2BE;
}

.bs-status-chip--custom .bs-status-dot {
  background: var(--bs-gold);
}

/* Sidebar Radio Navigation -> sculpted pill buttons */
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
  color: #C7D7E4 !important;
  margin: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
  width: 8px !important;
  height: 8px !important;
  min-width: 8px !important;
  min-height: 8px !important;
  margin-right: 0.6rem !important;
  border-radius: 50% !important;
  border: none !important;
  background: rgba(183, 208, 224, 0.28) !important;
  padding: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child > div {
  display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
  background: rgba(255, 255, 255, 0.08) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover p {
  color: #FFFFFF !important;
}

/* Active sculpted ice-blue pill */
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(180deg, #D5E5EE 0%, #A4C3D2 100%) !important;
  border-color: rgba(255, 255, 255, 0.55) !important;
  box-shadow:
    0 8px 16px rgba(8, 17, 28, 0.36),
    inset 0 2px 2px rgba(255, 255, 255, 0.72),
    inset 0 -2px 3px rgba(34, 58, 82, 0.20) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p {
  color: #132536 !important;
  font-weight: 700 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) > div:first-child {
  background: #2C6778 !important;
  box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.5);
}

/* Sidebar dark-navy inputs (sliders, selectboxes, multiselect) */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: rgba(15, 27, 42, 0.58) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  border-radius: 12px !important;
  box-shadow: inset 2px 2px 5px rgba(8, 16, 26, 0.42) !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] input {
  color: #EDF4F8 !important;
  -webkit-text-fill-color: #EDF4F8 !important;
}

[data-testid="stSidebar"] [data-baseweb="tag"] {
  background: linear-gradient(180deg, #5A9EAE, #3F7D8D) !important;
  border: 1px solid rgba(255, 255, 255, 0.28) !important;
  border-radius: 8px !important;
}

[data-testid="stSidebar"] [data-baseweb="tag"] span {
  color: #FFFFFF !important;
  font-size: 0.72rem !important;
  font-weight: 600 !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  background: #D7E8F2 !important;
  border: 2px solid #2A5B6B !important;
  box-shadow: 0 3px 8px rgba(0, 0, 0, 0.35) !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {
  color: #CBE0EC !important;
  font-variant-numeric: tabular-nums !important;
  font-size: 0.75rem !important;
}

/* Sidebar Bottom Card */
.bs-sidebar-card {
  margin-top: 1.35rem;
  padding: 0.9rem 0.9rem;
  border-radius: 16px;
  background: linear-gradient(180deg, rgba(16, 29, 44, 0.62), rgba(14, 24, 38, 0.78));
  border: 1px solid rgba(255, 255, 255, 0.10);
  box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.28);
  text-align: center;
  font-size: 0.73rem;
  line-height: 1.45;
  color: #A8C0D4;
}

.bs-sidebar-card strong {
  display: block;
  color: #E7F1F7;
  font-family: var(--bs-font-display);
  font-size: 0.86rem;
  margin-bottom: 0.2rem;
}

/* ---- Top Bar Title Row & Dark Sculpted Hero Card ---- */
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
  color: #F4F9FC;
  text-shadow: 0 2px 6px rgba(24, 42, 62, 0.30);
  letter-spacing: -0.02em;
  margin: 0;
}

.bs-topbar-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.42rem 0.95rem;
  border-radius: 999px;
  background: #D4E1E9;
  color: var(--bs-ink-soft);
  font-size: 0.77rem;
  font-weight: 600;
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
  border-radius: 22px;
  background:
    radial-gradient(420px 200px at 88% 20%, rgba(119, 194, 190, 0.18), transparent 65%),
    linear-gradient(135deg, var(--bs-hero-1) 0%, var(--bs-hero-2) 100%);
  border: 1px solid rgba(255, 255, 255, 0.16);
  box-shadow:
    10px 14px 28px rgba(22, 36, 52, 0.34),
    -4px -4px 12px rgba(235, 245, 252, 0.35),
    inset 0 1px 2px rgba(255, 255, 255, 0.24);
  animation: bsClayRise 380ms var(--bs-ease) both;
}

.bs-hero-copy {
  max-width: 64ch;
}

.bs-hero-eyebrow {
  font-size: 0.69rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.14em;
  color: #9FD0CF;
  margin-bottom: 0.38rem;
}

.bs-hero-title {
  font-family: var(--bs-font-display);
  font-size: clamp(1.38rem, 2.2vw, 1.82rem);
  font-weight: 600;
  color: #F4F9FC;
  line-height: 1.18;
  margin: 0;
  letter-spacing: -0.018em;
}

.bs-hero-sub {
  font-size: 0.90rem;
  color: #C3D5E3;
  margin: 0.42rem 0 0 0;
  line-height: 1.48;
}

.bs-hero-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.58rem 1.1rem;
  border-radius: 999px;
  background: linear-gradient(180deg, var(--bs-teal-1) 0%, var(--bs-teal-2) 100%);
  color: #FFFFFF;
  font-size: 0.80rem;
  font-weight: 600;
  border: 1px solid rgba(255, 255, 255, 0.28);
  box-shadow:
    0 8px 16px rgba(14, 28, 42, 0.38),
    inset 0 1px 1px rgba(255, 255, 255, 0.45);
  white-space: nowrap;
}

/* ---- Pastel Sculpted Clay KPI Cards ---- */
.bs-clay-kpi {
  border-radius: 20px;
  padding: 1.15rem 1.25rem;
  border: 1px solid rgba(255, 255, 255, 0.46);
  box-shadow: var(--bs-clay-shadow);
  animation: bsClayRise 440ms var(--bs-ease) both;
  transition: transform 200ms var(--bs-ease), box-shadow 200ms var(--bs-ease);
}

.bs-clay-kpi:hover {
  transform: translateY(-3px);
  box-shadow:
    10px 14px 26px rgba(28, 44, 62, 0.28),
    -6px -6px 16px rgba(242, 249, 255, 0.62),
    inset 1px 1px 1px rgba(255, 255, 255, 0.62);
}

.bs-clay-kpi--mint { background: linear-gradient(145deg, var(--bs-mint-1), var(--bs-mint-2)); }
.bs-clay-kpi--ice  { background: linear-gradient(145deg, var(--bs-ice-1), var(--bs-ice-2)); }
.bs-clay-kpi--sky  { background: linear-gradient(145deg, var(--bs-sky-1), var(--bs-sky-2)); }
.bs-clay-kpi--peri { background: linear-gradient(145deg, var(--bs-peri-1), var(--bs-peri-2)); }

.bs-clay-icon {
  width: 42px;
  height: 42px;
  border-radius: 13px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 0.72rem;
  background: linear-gradient(145deg, rgba(255, 255, 255, 0.62), rgba(200, 218, 230, 0.35));
  border: 1px solid rgba(255, 255, 255, 0.68);
  box-shadow:
    4px 5px 10px rgba(32, 48, 66, 0.16),
    -2px -2px 6px rgba(255, 255, 255, 0.62);
}

.bs-clay-kpi-label {
  font-size: 0.80rem;
  font-weight: 600;
  color: #1F3448;
  letter-spacing: 0.01em;
}

.bs-clay-kpi-value {
  font-family: var(--bs-font-display);
  font-size: clamp(1.65rem, 2.2vw, 2.1rem);
  font-weight: 700;
  color: #0D1C2B;
  line-height: 1.12;
  margin-top: 0.18rem;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.025em;
}

.bs-clay-kpi-detail {
  font-size: 0.74rem;
  color: #2A4156;
  margin-top: 0.25rem;
  font-weight: 500;
}

/* Native st.metric (for model_pages.py) */
[data-testid="stMetric"] {
  background: linear-gradient(145deg, var(--bs-ice-1), var(--bs-ice-2)) !important;
  border: 1px solid rgba(255, 255, 255, 0.50) !important;
  border-radius: 20px !important;
  padding: 1.05rem 1.2rem !important;
  box-shadow: var(--bs-clay-shadow) !important;
}

[data-testid="stMetricLabel"] p {
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  color: #283E53 !important;
}

[data-testid="stMetricValue"] {
  font-family: var(--bs-font-display) !important;
  color: #0E1F30 !important;
  font-weight: 700 !important;
  font-variant-numeric: tabular-nums !important;
}

/* ---- Section Label & Smoking Group Legend Pill Strip ---- */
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
  background: rgba(235, 243, 248, 0.52);
  padding: 0.24rem 0.7rem;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.55);
}

.bs-legend-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem 1.1rem;
  padding: 0.62rem 1rem;
  margin: 1rem 0 0.2rem 0;
  border-radius: 14px;
  background: linear-gradient(145deg, var(--bs-card-hi), var(--bs-card));
  border: 1px solid rgba(255, 255, 255, 0.45);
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
  box-shadow: inset 0 -1px 2px rgba(0, 0, 0, 0.22), 0 2px 4px rgba(0, 0, 0, 0.14);
}

/* ---- Raised Clay Cards for Charts & Tables ---- */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .bs-clay-marker),
[data-testid="stVerticalBlockBorderWrapper"]:has(.bs-clay-marker) {
  background: linear-gradient(155deg, #CAD7E0 0%, var(--bs-card) 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.46) !important;
  border-radius: 22px !important;
  padding: 0.9rem 1rem 0.85rem 1rem !important;
  margin-bottom: 1.05rem !important;
  box-shadow: var(--bs-clay-shadow) !important;
  animation: bsClayRise 480ms var(--bs-ease) both;
  transition: transform 200ms var(--bs-ease) !important;
}

[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .bs-clay-marker):hover,
[data-testid="stVerticalBlockBorderWrapper"]:has(.bs-clay-marker):hover {
  transform: translateY(-2px);
}

.bs-clay-marker {
  display: none;
}

/* Sculpted DataFrame container */
[data-testid="stDataFrame"] {
  background: linear-gradient(155deg, #D5E1E9 0%, #C4D2DC 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.52) !important;
  border-radius: 18px !important;
  padding: 0.5rem !important;
  box-shadow: var(--bs-clay-shadow) !important;
  overflow: hidden !important;
}

/* ---- Main-area Buttons & Download Buttons (sculpted teal pills) ---- */
[data-testid="stMain"] [data-testid="stButton"] > button,
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button {
  font-family: var(--bs-font-sans) !important;
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  color: var(--bs-ink) !important;
  background: linear-gradient(180deg, #D9E6EE 0%, #BACCD8 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.62) !important;
  border-radius: 999px !important;
  padding: 0.52rem 1.25rem !important;
  box-shadow: var(--bs-clay-shadow-sm) !important;
  transition: transform 160ms var(--bs-ease), filter 160ms var(--bs-ease) !important;
}

[data-testid="stMain"] [data-testid="stButton"] > button:hover,
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-1px);
  filter: brightness(1.03);
}

[data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"],
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stMain"] [data-testid="stDownloadButton"] > button {
  background: linear-gradient(180deg, var(--bs-teal-1) 0%, var(--bs-teal-2) 100%) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(255, 255, 255, 0.34) !important;
  border-radius: 999px !important;
  padding: 0.56rem 1.35rem !important;
  box-shadow:
    5px 7px 14px rgba(32, 56, 74, 0.28),
    -2px -2px 8px rgba(235, 246, 252, 0.35),
    inset 0 1px 1px rgba(255, 255, 255, 0.48) !important;
}

[data-testid="stMain"] [data-testid="stDownloadButton"] > button p,
[data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"] p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}

[data-testid="stMain"] [data-testid="stDownloadButton"] > button:hover,
[data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"]:hover {
  transform: translateY(-2px);
  filter: brightness(1.05);
}

/* ---- Main-area Inputs, Selects, Uploader, Expanders, Tabs, Alerts ---- */
[data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="base-input"],
[data-testid="stMain"] [data-baseweb="textarea"],
[data-testid="stMain"] [data-baseweb="select"] > div {
  background: #D5E2EA !important;
  color: var(--bs-ink) !important;
  border: 1px solid rgba(255, 255, 255, 0.56) !important;
  border-radius: 12px !important;
  box-shadow: var(--bs-clay-inset) !important;
}

[data-testid="stMain"] [data-baseweb="input"] input,
[data-testid="stMain"] [data-baseweb="textarea"] textarea,
[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] input {
  color: var(--bs-ink) !important;
  -webkit-text-fill-color: var(--bs-ink) !important;
}

/* Dropdown Popover */
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
  background: #D7E4EC !important;
  color: var(--bs-ink) !important;
  border: 1px solid rgba(255, 255, 255, 0.65) !important;
  border-radius: 14px !important;
  box-shadow: 0 16px 32px rgba(24, 42, 62, 0.28) !important;
}

[role="option"] {
  color: var(--bs-ink) !important;
}

[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background: rgba(78, 144, 159, 0.24) !important;
  color: #0D1C2B !important;
}

/* File Uploader */
[data-testid="stFileUploaderDropzone"] {
  background: linear-gradient(145deg, #D5E2EA, #C1D1DC) !important;
  border: 2px dashed rgba(63, 125, 141, 0.52) !important;
  border-radius: 20px !important;
  padding: 1.4rem 1.25rem !important;
  box-shadow: var(--bs-clay-shadow-sm) !important;
}

[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderFileName"] {
  color: var(--bs-ink) !important;
}

[data-testid="stFileUploaderDropzone"] small {
  color: var(--bs-ink-muted) !important;
}

[data-testid="stFileUploaderDropzone"] button {
  background: linear-gradient(180deg, var(--bs-teal-1), var(--bs-teal-2)) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 999px !important;
  font-weight: 600 !important;
}

/* Expanders & Forms */
[data-testid="stExpander"],
[data-testid="stForm"] {
  background: linear-gradient(155deg, #CFDCE5, #C0CFD9) !important;
  border: 1px solid rgba(255, 255, 255, 0.52) !important;
  border-radius: 20px !important;
  box-shadow: var(--bs-clay-shadow) !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
  color: var(--bs-ink) !important;
  font-weight: 600 !important;
}

[data-testid="stExpanderDetails"] {
  border-top: 1px solid rgba(255, 255, 255, 0.40) !important;
  padding: 1rem 1.15rem !important;
}

/* Alerts */
[data-testid="stAlert"],
[data-baseweb="notification"] {
  background: linear-gradient(145deg, #D8E5ED, #C4D4DE) !important;
  border: 1px solid rgba(255, 255, 255, 0.55) !important;
  border-left: 4px solid var(--bs-teal-2) !important;
  border-radius: 14px !important;
  color: var(--bs-ink) !important;
  box-shadow: var(--bs-clay-shadow-sm) !important;
}

[data-testid="stAlert"] p {
  color: var(--bs-ink) !important;
  font-weight: 500 !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
  border-left-color: var(--bs-gold) !important;
  background: linear-gradient(145deg, #EFE7D4, #DFD3B8) !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
  border-left-color: #C95B5B !important;
  background: linear-gradient(145deg, #EEDADA, #DEC4C4) !important;
}

/* Checkbox */
[data-testid="stCheckbox"] label input:checked + span,
[data-testid="stCheckbox"] [aria-checked="true"] {
  background-color: var(--bs-teal-2) !important;
  border-color: var(--bs-teal-2) !important;
}

/* Tabs */
[data-testid="stTabs"] button[role="tab"] {
  color: var(--bs-ink-muted) !important;
  font-weight: 600 !important;
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--bs-navy-2) !important;
  border-bottom: 3px solid var(--bs-teal-2) !important;
}

/* Empty State & Download Action Cards */
.bs-empty-card {
  background: linear-gradient(145deg, var(--bs-card-hi), var(--bs-card));
  border: 1px solid rgba(255, 255, 255, 0.48);
  border-radius: 20px;
  padding: 2rem 1.5rem;
  text-align: center;
  box-shadow: var(--bs-clay-shadow);
  margin: 0.9rem 0;
}

.bs-empty-title {
  font-family: var(--bs-font-display);
  font-size: 1.24rem;
  font-weight: 600;
  color: var(--bs-ink);
  margin: 0;
}

.bs-empty-body {
  font-size: 0.87rem;
  color: var(--bs-ink-muted);
  margin: 0.42rem auto 0 auto;
  max-width: 48ch;
}

.bs-dl-card {
  background: linear-gradient(145deg, #D3E1E9, #BFCFD9);
  border: 1px solid rgba(255, 255, 255, 0.52);
  border-radius: 20px;
  padding: 1.2rem 1.35rem;
  margin-bottom: 0.8rem;
  box-shadow: var(--bs-clay-shadow);
}

.bs-dl-tag {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--bs-teal-2);
}

.bs-dl-title {
  font-family: var(--bs-font-display);
  font-size: 1.18rem;
  font-weight: 600;
  color: var(--bs-ink);
  margin: 0.25rem 0 0.25rem 0;
}

.bs-dl-desc {
  font-size: 0.84rem;
  color: var(--bs-ink-muted);
  margin: 0;
  line-height: 1.45;
}
</style>
"""


# ---------------------------------------------------------------------------
# Pure HTML/SVG visual helpers (no JS, no computations)
# ---------------------------------------------------------------------------
_ICONS = {
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "lungs": '<path d="M12 3v9"/><path d="M12 12c-1.8 0-3.2 1.2-3.9 3.1C7.4 17 6.3 20 4.5 20c-1.4 0-2.1-1.3-2-3.3.1-2.5 1.1-5.6 2.8-7.4C6.6 8 8 8 9.2 9.4"/><path d="M12 12c1.8 0 3.2 1.2 3.9 3.1.7 1.9 1.8 4.9 3.6 4.9 1.4 0 2.1-1.3 2-3.3-.1-2.5-1.1-5.6-2.8-7.4C17.4 8 16 8 14.8 9.4"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
    "copy": '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "db": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
}


def _svg(name, color="#23485E", size=20):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{_ICONS[name]}</svg>'
    )


def _topbar(title, pill_text):
    st.markdown(
        f"""
        <div class="bs-topbar">
          <h1 class="bs-topbar-title">{title}</h1>
          <span class="bs-topbar-pill">{pill_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _hero_card(eyebrow, title, subtitle, badge_text):
    st.markdown(
        f"""
        <div class="bs-hero">
          <div class="bs-hero-copy">
            <div class="bs-hero-eyebrow">{eyebrow}</div>
            <h2 class="bs-hero-title">{title}</h2>
            <p class="bs-hero-sub">{subtitle}</p>
          </div>
          <div class="bs-hero-badge">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _clay_kpi(label, value, detail, icon="lungs", tone="mint"):
    st.markdown(
        f"""
        <div class="bs-clay-kpi bs-clay-kpi--{tone}">
          <div class="bs-clay-icon">{_svg(icon)}</div>
          <div class="bs-clay-kpi-label">{label}</div>
          <div class="bs-clay-kpi-value">{value}</div>
          <div class="bs-clay-kpi-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _section_label(text, note=None):
    note_html = f'<span class="bs-section-note">{note}</span>' if note else ""
    st.markdown(
        f'<div class="bs-section-label"><span>{text}</span>{note_html}</div>',
        unsafe_allow_html=True,
    )


def _group_legend():
    chips = "".join(
        f'<span class="bs-legend-chip">'
        f'<span class="bs-dot" style="background:{GROUP_COLORS[name]};"></span>'
        f'{name}</span>'
        for name in GROUPS
    )
    st.markdown(
        f'<div class="bs-legend-bar">'
        f'<span class="bs-legend-cap">Smoking group key</span>{chips}</div>',
        unsafe_allow_html=True,
    )


def _empty_card(title, body):
    st.markdown(
        f"""
        <div class="bs-empty-card">
          <p class="bs-empty-title">{title}</p>
          <p class="bs-empty-body">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_brand(using_custom):
    chip_cls = "bs-status-chip bs-status-chip--custom" if using_custom else "bs-status-chip"
    chip_txt = "Custom CSV active" if using_custom else "NHANES 2011–12"
    st.sidebar.markdown(
        f"""
        <div class="bs-profile">
          <div class="bs-avatar" aria-hidden="true">{_svg("lungs", color="#CFE8ED", size=34)}</div>
          <div class="bs-profile-name">BreatheScope</div>
          <div class="bs-profile-sub">Lung-Function Analytics</div>
          <div class="{chip_cls}">
            <span class="bs-status-dot"></span>
            <span>{chip_txt}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_foot():
    st.sidebar.markdown(
        """
        <div class="bs-sidebar-card">
          <strong>NHANES 2011–2012</strong>
          Educational exploration only. Not intended for clinical diagnosis or causal conclusions.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Original application functions (logic, names, keys & signatures unchanged)
# ---------------------------------------------------------------------------
@st.cache_data
def load_default():
    return pd.read_csv(DATA_PATH)


def prepare_upload(file):
    """Accept a cleaned CSV, or a merged NHANES CSV that still needs cleaning."""
    data = pd.read_csv(file)
    if "SEQN" in data.columns:
        data_validator.validate_columns(data, list(COLUMN_MAPPING))
        data = data_cleaner.clean_dataset(data[list(COLUMN_MAPPING)])
    data_validator.validate_columns(data, REQUIRED)
    if data.empty:
        raise ValueError("No eligible records in this file.")
    return data


def upload_page(data):
    _topbar("Data Upload and Quality", "CSV Validation")
    _hero_card(
        "Dataset Ingestion",
        "Manage Your Active Cohort",
        "Upload a cleaned CSV or merged NHANES file that requires cleaning, review missingness, or restore the default dataset.",
        "Ready for CSV",
    )

    file = st.file_uploader("Upload a cleaned or merged NHANES CSV", type="csv")
    btn_left, btn_right, _ = st.columns([1.2, 1.4, 2.4])
    with btn_left:
        if file and st.button("Use this file", type="primary", use_container_width=True):
            try:
                st.session_state.data = prepare_upload(file)
                st.rerun()
            except (DataToolkitError, ValueError, KeyError) as error:
                st.error(f"Could not use this file: {error}")
    with btn_right:
        if st.button("Load the default dataset", use_container_width=True):
            st.session_state.pop("data", None)
            st.rerun()

    _section_label("Quality Summary", "Active dataset")
    for column, (label, value, detail, icon, tone) in zip(st.columns(3), [
            ("Records", len(data), "Eligible participant rows", "db", "mint"),
            ("Missing values", int(data.isna().sum().sum()), "Empty cells across columns", "alert", "sky"),
            ("Duplicate rows", int(data.duplicated().sum()), "Exact duplicate records", "copy", "peri")]):
        with column:
            _clay_kpi(label, f"{value:,}", detail, icon=icon, tone=tone)

    left_tbl, right_tbl = st.columns([1, 2.1], gap="medium")
    with left_tbl:
        _section_label("Missing values by column")
        st.dataframe(data.isna().sum().rename("missing"), use_container_width=True)
    with right_tbl:
        _section_label("Preview", "First 10 rows")
        st.dataframe(data.head(10), use_container_width=True)

    with st.expander("Enter records manually (stored for this session only)"):
        render_entry()


def filter_data(data):
    st.sidebar.header("Filters")
    low, high = int(data["age"].min()), int(data["age"].max())
    ages = st.sidebar.slider("Age range", low, high, (low, high))
    groups = st.sidebar.multiselect("Smoking group", GROUPS, default=GROUPS)
    sex = st.sidebar.selectbox("Sex", ["All", *SEX],
                               format_func=lambda x: SEX.get(x, x))
    race = st.sidebar.selectbox("Race / Ethnicity", ["All", *RACE_ETHNICITY],
                                format_func=lambda x: RACE_ETHNICITY.get(x, x))
    result = data[data["age"].between(*ages)
                  & data["smoking_group"].isin(groups)]
    if sex != "All":
        result = result[result["sex"] == sex]
    if race != "All":
        result = result[result["race_ethnicity"] == race]
    return result


def overview_page(data):
    _topbar("Dashboard", "NHANES 2011–2012")
    _hero_card(
        "Smoking History & Spirometry",
        "BreatheScope: Lung-Function Analytics",
        "Interactive exploration of FEV1 and FEV1/FVC across never, former, and current smoking histories.",
        f"{len(data):,} Participants" if not data.empty else "No Matches",
    )
    st.info("Educational exploration of NHANES 2011-2012. "
            "Not for diagnosis or causal conclusions.")
    if data.empty:
        _empty_card(
            "No matching participants",
            "Widen the age range, smoking group, sex, or race/ethnicity filters in the sidebar to see cohort metrics.",
        )
        st.warning("No participants match the filters.")
        return

    _section_label("Cohort Snapshot", "Filtered sample")
    first, second, third = st.columns(3, gap="medium")
    with first:
        _clay_kpi("Participants", f"{len(data):,}", "Matching active filters", icon="users", tone="mint")
    with second:
        _clay_kpi("Mean FEV1", f"{data['fev1'].mean():,.0f} mL", "Forced expiratory volume (1 s)", icon="lungs", tone="sky")
    with third:
        _clay_kpi("Mean FEV1/FVC", f"{(data['fev1'] / data['fvc']).mean():.3f}", "Mean airflow ratio", icon="activity", tone="peri")

    _group_legend()
    _section_label("Participant Preview", "First 10 rows")
    st.dataframe(data.head(10), use_container_width=True)


def show(fig, ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend = ax.legend()
    if legend is not None:
        legend.get_frame().set_linewidth(0.8)
    fig.tight_layout(pad=1.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def charts_page(data):
    _topbar("Smoking-Group Exploration", "Spirometry Charts")
    _group_legend()
    outliers = st.checkbox("Show outliers on box plot", value=True)
    groups = {name: data[data["smoking_group"] == name] for name in GROUPS}
    groups = {name: rows for name, rows in groups.items() if len(rows)}
    if not groups:
        _empty_card(
            "No participants to plot",
            "Adjust the sidebar filters so at least one smoking group contains matching records.",
        )
        st.warning("No participants match the filters.")
        return
    colors = GROUP_COLORS
    left, right = st.columns(2, gap="medium")

    with left:
        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.bar(
                    name, len(rows),
                    color=colors[name],
                    edgecolor="#1B2F44",
                    linewidth=0.7,
                    width=0.56,
                    label=name,
                )
            ax.grid(axis="x", visible=False)
            show(fig, ax, "Participants by smoking group",
                 "Smoking group", "Participants")

        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            boxes = ax.boxplot(
                [rows["fev1"] for rows in groups.values()],
                showfliers=outliers,
                patch_artist=True,
                widths=0.52,
                medianprops={"color": "#0F1E2E", "linewidth": 1.9},
                whiskerprops={"color": SLATE_TEXT, "linewidth": 1.2},
                capprops={"color": SLATE_TEXT, "linewidth": 1.2},
                flierprops={"marker": "o", "markersize": 3.4,
                            "markerfacecolor": "#486076",
                            "markeredgecolor": "none", "alpha": 0.45},
            )
            for name, box in zip(groups, boxes["boxes"]):
                box.set_facecolor(colors[name])
                box.set_edgecolor("#1B2F44")
                box.set_linewidth(0.85)
                box.set_alpha(0.92)
                box.set_label(name)
            ax.set_xticks(range(1, len(groups) + 1), list(groups))
            ax.grid(axis="x", visible=False)
            show(fig, ax, "FEV1 by smoking group", "Smoking group", "FEV1 (mL)")

    with right:
        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            ax.hist(
                [rows["fev1"] for rows in groups.values()],
                bins=30,
                stacked=True,
                label=list(groups),
                color=[colors[name] for name in groups],
                edgecolor=SLATE_CARD,
                linewidth=0.35,
            )
            ax.grid(axis="x", visible=False)
            show(fig, ax, "FEV1 distribution", "FEV1 (mL)", "Participants")

        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.scatter(
                    rows["age"], rows["fev1"],
                    s=15, alpha=0.62,
                    color=colors[name],
                    edgecolors="none",
                    label=name,
                )
            show(fig, ax, "Age vs FEV1", "Age (years)", "FEV1 (mL)")

    results = LungAnalyzer().analyze(pd.concat(groups.values()))
    _section_label("Statistical Tables", "LungAnalyzer")
    st.subheader("Descriptive statistics")
    st.dataframe(results["statistics"].round(1), use_container_width=True)
    corr_col, out_col = st.columns(2, gap="medium")
    with corr_col:
        st.subheader("Correlation")
        st.dataframe(results["correlation"].round(2), use_container_width=True)
    with out_col:
        st.subheader("Outliers (1.5 x IQR rule)")
        st.dataframe(results["outliers"], use_container_width=True)


def downloads_page(data):
    _topbar("Downloads", "Export Center")
    left, right = st.columns(2, gap="medium")

    with left:
        st.markdown(
            f"""
            <div class="bs-dl-card">
              <div class="bs-dl-tag">Dataset Export · CSV</div>
              <div class="bs-dl-title">Filtered cleaned data</div>
              <p class="bs-dl-desc">Contains {len(data):,} participant rows matching the current sidebar filters.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download filtered cleaned data (CSV)",
            data.to_csv(index=False),
            "breathescope_cleaned_data.csv",
            "text/csv",
            use_container_width=True,
        )

    model = load_model()
    with right:
        if model is not None:
            st.markdown(
                """
                <div class="bs-dl-card">
                  <div class="bs-dl-tag">Metrics Export · JSON</div>
                  <div class="bs-dl-title">Evaluation summary</div>
                  <p class="bs-dl-desc">Filtered record count paired with the trained model's evaluation metrics.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            summary = {"filtered_records": len(data),
                       "model_metrics": model.metrics.to_dict(orient="index")}
            st.download_button(
                "Download evaluation summary (JSON)",
                json.dumps(summary, indent=4),
                "breathescope_summary.json",
                "application/json",
                use_container_width=True,
            )
        else:
            _empty_card(
                "Model summary unavailable",
                "Load or train the evaluation model to enable JSON summary export.",
            )


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    using_custom = st.session_state.get("data") is not None
    _render_sidebar_brand(using_custom)

    page = st.sidebar.radio("Page", [
        "Overview", "Data Upload and Quality", "Smoking-Group Exploration",
        "Model Results", "Prediction", "Downloads"])

    if page == "Model Results":
        _render_sidebar_foot()
        _topbar("Model Results", "Evaluation")
        render_model_results()
        return
    if page == "Prediction":
        _render_sidebar_foot()
        _topbar("Prediction", "FEV1 Estimator")
        render_prediction_form()
        return

    try:
        data = st.session_state.get("data")
        data = load_default() if data is None else data
    except FileNotFoundError:
        _render_sidebar_foot()
        st.error(f"Default dataset not found: {DATA_PATH}")
        return

    if page == "Data Upload and Quality":
        _render_sidebar_foot()
        upload_page(data)
        return
    filtered = filter_data(data)
    _render_sidebar_foot()
    if page == "Overview":
        overview_page(filtered)
    elif page == "Smoking-Group Exploration":
        charts_page(filtered)
    else:
        downloads_page(filtered)


if __name__ == "__main__":
    main()
