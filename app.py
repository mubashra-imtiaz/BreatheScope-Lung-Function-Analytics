"""BreatheScope Streamlit app (run: streamlit run app.py).

Styling targets Streamlit 1.38–1.44+ using stable data-testid and data-baseweb
selectors. All theme rules live in this single file with pure CSS + HTML (no JS
and no st.components) so light-mode browsers still render the full dark palette.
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

# Fixed visual palette (matches CSS custom properties below)
INK_DEEP = "#0B1325"
INK_SURFACE = "#132238"
SAGE = "#7FB3A4"
CELADON = "#A9CDBE"
GOLD = "#F2B53A"
STONE = "#F4F1EA"
FORMER_INDIGO = "#243B5E"

GROUP_COLORS = {
    "Never smoker": SAGE,
    "Former smoker": FORMER_INDIGO,
    "Current smoker": GOLD,
}

# ---------------------------------------------------------------------------
# Matplotlib global styling — warm stone canvas with indigo ink typography
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "figure.facecolor": STONE,
    "axes.facecolor": STONE,
    "savefig.facecolor": STONE,
    "figure.dpi": 130,
    "figure.figsize": (6.4, 4.1),
    "font.family": "sans-serif",
    "font.sans-serif": ["Plus Jakarta Sans", "Inter", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "text.color": INK_DEEP,
    "axes.labelcolor": "#2C3B52",
    "axes.labelsize": 9.5,
    "axes.labelweight": 600,
    "axes.labelpad": 8,
    "axes.titlecolor": INK_DEEP,
    "axes.titlesize": 12.2,
    "axes.titleweight": 700,
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.edgecolor": "#C9C3B6",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#DDD7CB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.9,
    "xtick.color": "#46556B",
    "ytick.color": "#46556B",
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 7,
    "ytick.major.pad": 6,
    "legend.frameon": True,
    "legend.facecolor": "#FAF8F4",
    "legend.edgecolor": "#DBD5C9",
    "legend.framealpha": 0.96,
    "legend.fontsize": 8.4,
    "legend.borderpad": 0.55,
    "legend.handlelength": 1.4,
})

# ---------------------------------------------------------------------------
# Global CSS — single block, pure CSS, full dark-mode lock for Streamlit 1.38+
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  color-scheme: dark;
  --bs-ink: #0B1325;
  --bs-ink-soft: #0F1A30;
  --bs-surface: #132238;
  --bs-surface-elev: #192C47;
  --bs-glass: rgba(19, 34, 56, 0.58);
  --bs-glass-strong: rgba(19, 34, 56, 0.78);
  --bs-celadon: #A9CDBE;
  --bs-sage: #7FB3A4;
  --bs-gold: #F2B53A;
  --bs-stone: #F4F1EA;
  --bs-stone-muted: #E9E4DA;
  --bs-text: #F4F1EA;
  --bs-text-muted: #AEBDCE;
  --bs-text-subtle: #8296AD;
  --bs-border: rgba(169, 205, 190, 0.16);
  --bs-border-strong: rgba(169, 205, 190, 0.34);
  --bs-font-display: 'Fraunces', Georgia, 'Times New Roman', serif;
  --bs-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --bs-radius-sm: 8px;
  --bs-radius-md: 12px;
  --bs-radius-lg: 16px;
  --bs-shadow-panel: 0 14px 36px -18px rgba(3, 7, 16, 0.72);
  --bs-shadow-stone: 0 18px 42px -20px rgba(3, 7, 16, 0.78);
  --bs-ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ---- Motion ---- */
@keyframes bsFadeUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation: none !important;
    transition: none !important;
    scroll-behavior: auto !important;
  }
}

/* ---- Base canvas (forced dark regardless of browser theme) ---- */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  color-scheme: dark !important;
  background-color: var(--bs-ink) !important;
  color: var(--bs-text) !important;
  font-family: var(--bs-font-sans) !important;
}

[data-testid="stAppViewContainer"] {
  background-image:
    radial-gradient(1200px 600px at 88% -8%, rgba(127, 179, 164, 0.10), transparent 60%),
    radial-gradient(900px 520px at 10% 105%, rgba(242, 181, 58, 0.055), transparent 60%),
    linear-gradient(180deg, #0B1325 0%, #0D172B 55%, #0A1222 100%) !important;
  background-attachment: fixed !important;
}

[data-testid="stMain"], .main {
  background: transparent !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
  max-width: 1260px !important;
  padding-top: 2.1rem !important;
  padding-bottom: 3.5rem !important;
  padding-left: 2.2rem !important;
  padding-right: 2.2rem !important;
}

/* ---- Keep header, toolbar & sidebar collapse arrow intact ---- */
[data-testid="stHeader"] {
  background: rgba(11, 19, 37, 0.78) !important;
  backdrop-filter: blur(14px) !important;
  -webkit-backdrop-filter: blur(14px) !important;
  border-bottom: 1px solid rgba(169, 205, 190, 0.10) !important;
}

[data-testid="stToolbar"] button,
[data-testid="stToolbar"] a,
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
  color: var(--bs-celadon) !important;
  border-radius: var(--bs-radius-sm) !important;
}

[data-testid="stToolbar"] button:hover,
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="collapsedControl"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {
  background: rgba(169, 205, 190, 0.12) !important;
  color: var(--bs-stone) !important;
}

[data-testid="stDecoration"] {
  background: linear-gradient(90deg, var(--bs-sage), var(--bs-gold), var(--bs-celadon)) !important;
  opacity: 0.75 !important;
  height: 2px !important;
}

/* ---- Typography defaults ---- */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
  font-family: var(--bs-font-display) !important;
  color: var(--bs-stone) !important;
  letter-spacing: -0.018em !important;
  font-weight: 500 !important;
}

[data-testid="stMain"] h1 {
  font-size: clamp(1.85rem, 2.7vw, 2.45rem) !important;
  line-height: 1.12 !important;
  margin-bottom: 0.5rem !important;
}

[data-testid="stMain"] h2 {
  font-size: 1.45rem !important;
  margin-top: 1.4rem !important;
  margin-bottom: 0.5rem !important;
}

[data-testid="stMain"] h3 {
  font-size: 1.18rem !important;
  margin-top: 1.2rem !important;
  margin-bottom: 0.45rem !important;
  color: var(--bs-celadon) !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
  font-family: var(--bs-font-sans) !important;
  color: var(--bs-text) !important;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
  color: var(--bs-text-muted) !important;
}

[data-testid="stMain"] a {
  color: var(--bs-celadon) !important;
  text-decoration-color: rgba(169, 205, 190, 0.45) !important;
}

[data-testid="stMain"] a:hover {
  color: var(--bs-gold) !important;
}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #091020 0%, #0E1A30 62%, #0B1426 100%) !important;
  border-right: 1px solid var(--bs-border) !important;
  box-shadow: 10px 0 36px -26px rgba(0, 0, 0, 0.85) !important;
}

[data-testid="stSidebarContent"] {
  padding-top: 1.25rem !important;
  padding-left: 1.1rem !important;
  padding-right: 1.1rem !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  font-family: var(--bs-font-display) !important;
  color: var(--bs-stone) !important;
  letter-spacing: -0.012em !important;
}

[data-testid="stSidebar"] h2 {
  font-size: 0.78rem !important;
  font-family: var(--bs-font-sans) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.14em !important;
  font-weight: 700 !important;
  color: var(--bs-celadon) !important;
  margin-top: 1.45rem !important;
  margin-bottom: 0.55rem !important;
  padding-top: 1.05rem !important;
  border-top: 1px solid var(--bs-border) !important;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  font-family: var(--bs-font-sans) !important;
  font-size: 0.79rem !important;
  font-weight: 600 !important;
  color: var(--bs-text-muted) !important;
  letter-spacing: 0.02em !important;
}

/* Sidebar Brand Block */
.bs-brand {
  padding: 0.2rem 0.15rem 1.05rem 0.15rem;
  border-bottom: 1px solid var(--bs-border);
  margin-bottom: 1.05rem;
}

.bs-brand-top {
  display: flex;
  align-items: center;
  gap: 0.65rem;
}

.bs-brand-mark {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: linear-gradient(135deg, rgba(169, 205, 190, 0.22), rgba(19, 34, 56, 0.9));
  border: 1px solid rgba(169, 205, 190, 0.34);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  box-shadow: inset 0 1px 0 rgba(244, 241, 234, 0.14);
}

.bs-brand-name {
  font-family: var(--bs-font-display);
  font-size: 1.38rem;
  font-weight: 500;
  color: var(--bs-stone);
  line-height: 1.05;
  letter-spacing: -0.02em;
}

.bs-brand-sub {
  font-family: var(--bs-font-sans);
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: var(--bs-text-subtle);
  margin-top: 0.2rem;
}

.bs-status-pill {
  margin-top: 0.85rem;
  display: inline-flex;
  align-items: center;
  gap: 0.48rem;
  padding: 0.32rem 0.65rem;
  border-radius: 999px;
  background: rgba(19, 34, 56, 0.82);
  border: 1px solid var(--bs-border);
  font-size: 0.71rem;
  font-weight: 500;
  color: var(--bs-celadon);
  letter-spacing: 0.01em;
}

.bs-status-pill--custom {
  color: var(--bs-gold);
  border-color: rgba(242, 181, 58, 0.36);
  background: rgba(242, 181, 58, 0.09);
}

.bs-status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  flex-shrink: 0;
}

/* Sidebar Navigation Radio -> tactile vertical pill rail */
[data-testid="stSidebar"] [data-testid="stRadio"] > [data-testid="stWidgetLabel"] {
  margin-bottom: 0.35rem !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
  display: flex !important;
  flex-direction: column !important;
  gap: 0.24rem !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
  display: flex !important;
  align-items: center !important;
  width: 100% !important;
  padding: 0.56rem 0.78rem !important;
  margin: 0 !important;
  border-radius: var(--bs-radius-sm) !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  cursor: pointer !important;
  transition: background-color 160ms var(--bs-ease), border-color 160ms var(--bs-ease), transform 160ms var(--bs-ease) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label p {
  font-size: 0.86rem !important;
  font-weight: 500 !important;
  color: var(--bs-text-muted) !important;
  line-height: 1.25 !important;
  transition: color 160ms var(--bs-ease) !important;
}

/* Replace default radio circle with compact rail indicator */
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
  width: 6px !important;
  height: 6px !important;
  min-width: 6px !important;
  min-height: 6px !important;
  margin-right: 0.55rem !important;
  border-radius: 999px !important;
  background: rgba(169, 205, 190, 0.22) !important;
  border: none !important;
  padding: 0 !important;
  transform: scale(0.85);
  transition: background-color 160ms var(--bs-ease), transform 160ms var(--bs-ease) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child > div {
  display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
  background: rgba(169, 205, 190, 0.08) !important;
  border-color: rgba(169, 205, 190, 0.14) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover p {
  color: var(--bs-stone) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(127, 179, 164, 0.20) 0%, rgba(19, 34, 56, 0.85) 100%) !important;
  border-color: rgba(169, 205, 190, 0.30) !important;
  box-shadow: inset 3px 0 0 var(--bs-gold) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p {
  color: var(--bs-stone) !important;
  font-weight: 600 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) > div:first-child {
  background: var(--bs-gold) !important;
  transform: scale(1.05);
}

/* ---- Editorial Page Header ---- */
.bs-page-header {
  padding: 0.2rem 0 1.25rem 0;
  margin-bottom: 1.35rem;
  border-bottom: 1px solid var(--bs-border);
  animation: bsFadeUp 360ms var(--bs-ease) both;
}

.bs-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  font-family: var(--bs-font-sans);
  font-size: 0.70rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.15em;
  color: var(--bs-celadon);
  margin-bottom: 0.48rem;
}

.bs-eyebrow::before {
  content: "";
  display: inline-block;
  width: 18px;
  height: 1.5px;
  background: var(--bs-gold);
}

.bs-title {
  font-family: var(--bs-font-display) !important;
  font-size: clamp(1.9rem, 2.8vw, 2.65rem) !important;
  font-weight: 500 !important;
  line-height: 1.09 !important;
  letter-spacing: -0.024em !important;
  color: var(--bs-stone) !important;
  margin: 0 !important;
}

.bs-subtitle {
  font-family: var(--bs-font-sans);
  font-size: 0.94rem;
  line-height: 1.55;
  color: var(--bs-text-muted);
  margin: 0.55rem 0 0 0;
  max-width: 68ch;
}

/* ---- Section Label ---- */
.bs-section-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-family: var(--bs-font-sans);
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: var(--bs-celadon);
  margin: 1.45rem 0 0.6rem 0;
}

.bs-section-label span.bs-section-note {
  font-weight: 500;
  text-transform: none;
  letter-spacing: 0.01em;
  color: var(--bs-text-subtle);
  font-size: 0.76rem;
}

/* ---- Custom Glassy KPI Cards ---- */
.bs-kpi-card {
  position: relative;
  background: var(--bs-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--bs-border);
  border-radius: var(--bs-radius-md);
  padding: 1.15rem 1.3rem 1.1rem 1.3rem;
  box-shadow: var(--bs-shadow-panel);
  overflow: hidden;
  animation: bsFadeUp 420ms var(--bs-ease) both;
  transition: transform 200ms var(--bs-ease), border-color 200ms var(--bs-ease), background-color 200ms var(--bs-ease);
}

.bs-kpi-card::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  background: var(--bs-sage);
  opacity: 0.85;
}

.bs-kpi-card--gold::before { background: var(--bs-gold); }
.bs-kpi-card--celadon::before { background: var(--bs-celadon); }

.bs-kpi-card:hover {
  transform: translateY(-2px);
  border-color: var(--bs-border-strong);
  background: var(--bs-glass-strong);
}

.bs-kpi-label {
  font-family: var(--bs-font-sans);
  font-size: 0.70rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: var(--bs-text-muted);
}

.bs-kpi-value {
  font-family: var(--bs-font-display);
  font-size: clamp(1.65rem, 2.2vw, 2.15rem);
  font-weight: 500;
  color: var(--bs-stone);
  line-height: 1.12;
  margin-top: 0.42rem;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
}

.bs-kpi-detail {
  font-family: var(--bs-font-sans);
  font-size: 0.74rem;
  color: var(--bs-text-subtle);
  margin-top: 0.34rem;
}

/* Native st.metric (used by model_pages.py) */
[data-testid="stMetric"] {
  background: var(--bs-glass) !important;
  backdrop-filter: blur(14px) !important;
  -webkit-backdrop-filter: blur(14px) !important;
  border: 1px solid var(--bs-border) !important;
  border-top: 2px solid var(--bs-sage) !important;
  border-radius: var(--bs-radius-md) !important;
  padding: 1rem 1.2rem !important;
  box-shadow: var(--bs-shadow-panel) !important;
  transition: transform 200ms var(--bs-ease), border-color 200ms var(--bs-ease) !important;
}

[data-testid="stMetric"]:hover {
  transform: translateY(-2px);
  border-color: var(--bs-border-strong) !important;
}

[data-testid="stMetricLabel"] p {
  font-size: 0.70rem !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.12em !important;
  color: var(--bs-text-muted) !important;
}

[data-testid="stMetricValue"] {
  font-family: var(--bs-font-display) !important;
  color: var(--bs-stone) !important;
  font-variant-numeric: tabular-nums !important;
}

[data-testid="stMetricDelta"] {
  font-family: var(--bs-font-sans) !important;
}

/* ---- Smoking Group Key Strip ---- */
.bs-legend-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem 1.1rem;
  padding: 0.62rem 0.95rem;
  margin-top: 1.05rem;
  border-radius: var(--bs-radius-sm);
  background: rgba(19, 34, 56, 0.44);
  border: 1px solid var(--bs-border);
  font-size: 0.77rem;
  color: var(--bs-text-muted);
}

.bs-legend-title {
  text-transform: uppercase;
  letter-spacing: 0.11em;
  font-size: 0.67rem;
  font-weight: 700;
  color: var(--bs-text-subtle);
  margin-right: 0.25rem;
}

.bs-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  color: var(--bs-stone);
  font-weight: 500;
}

.bs-swatch {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  display: inline-block;
  border: 1px solid rgba(244, 241, 234, 0.28);
}

/* ---- Stone Cards (#F4F1EA) for Charts & DataFrames ---- */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .bs-stone-marker),
[data-testid="stVerticalBlockBorderWrapper"]:has(.bs-stone-marker) {
  background: var(--bs-stone) !important;
  color: var(--bs-ink) !important;
  border: 1px solid rgba(11, 19, 37, 0.12) !important;
  border-radius: var(--bs-radius-lg) !important;
  padding: 0.9rem 1rem 0.85rem 1rem !important;
  margin-bottom: 1.05rem !important;
  box-shadow: var(--bs-shadow-stone) !important;
  animation: bsFadeUp 460ms var(--bs-ease) both;
  transition: transform 220ms var(--bs-ease), box-shadow 220ms var(--bs-ease) !important;
}

[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .bs-stone-marker):hover,
[data-testid="stVerticalBlockBorderWrapper"]:has(.bs-stone-marker):hover {
  transform: translateY(-2px);
  box-shadow: 0 22px 48px -20px rgba(3, 7, 16, 0.86) !important;
}

.bs-stone-marker {
  display: none;
}

/* Frame every dataframe cleanly on stone */
[data-testid="stDataFrame"] {
  background: var(--bs-stone) !important;
  border: 1px solid rgba(11, 19, 37, 0.12) !important;
  border-radius: var(--bs-radius-md) !important;
  padding: 0.45rem !important;
  box-shadow: var(--bs-shadow-stone) !important;
  overflow: hidden !important;
}

/* Inside a stone card, remove double frame on nested table */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .bs-stone-marker) [data-testid="stDataFrame"] {
  box-shadow: none !important;
  border: none !important;
  padding: 0 !important;
}

/* ---- Empty State Card ---- */
.bs-empty-state {
  background: var(--bs-glass);
  backdrop-filter: blur(12px);
  border: 1px dashed var(--bs-border-strong);
  border-radius: var(--bs-radius-md);
  padding: 2rem 1.5rem;
  text-align: center;
  margin: 0.9rem 0;
  animation: bsFadeUp 340ms var(--bs-ease) both;
}

.bs-empty-title {
  font-family: var(--bs-font-display);
  font-size: 1.25rem;
  color: var(--bs-stone);
  margin: 0;
}

.bs-empty-body {
  font-family: var(--bs-font-sans);
  font-size: 0.87rem;
  color: var(--bs-text-muted);
  margin: 0.42rem auto 0 auto;
  max-width: 48ch;
}

/* ---- Alerts (info, warning, error, success) ---- */
[data-testid="stAlert"],
[data-baseweb="notification"] {
  background: var(--bs-glass-strong) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border: 1px solid var(--bs-border) !important;
  border-left: 3px solid var(--bs-celadon) !important;
  border-radius: var(--bs-radius-sm) !important;
  color: var(--bs-stone) !important;
  box-shadow: 0 8px 24px -16px rgba(0, 0, 0, 0.7) !important;
}

[data-testid="stAlert"] p,
[data-baseweb="notification"] p {
  color: var(--bs-stone) !important;
  font-size: 0.88rem !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  background: rgba(242, 181, 58, 0.10) !important;
  border-color: rgba(242, 181, 58, 0.30) !important;
  border-left: 3px solid var(--bs-gold) !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background: rgba(217, 92, 92, 0.12) !important;
  border-color: rgba(217, 92, 92, 0.36) !important;
  border-left: 3px solid #E57A7A !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
  background: rgba(127, 179, 164, 0.13) !important;
  border-color: rgba(127, 179, 164, 0.38) !important;
  border-left: 3px solid var(--bs-sage) !important;
}

/* ---- Buttons & Download Buttons ---- */
[data-testid="stButton"] > button,
[data-testid="stFormSubmitButton"] > button,
[data-testid="stDownloadButton"] > button {
  font-family: var(--bs-font-sans) !important;
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em !important;
  color: var(--bs-stone) !important;
  background: linear-gradient(180deg, #1B304D 0%, #132238 100%) !important;
  border: 1px solid var(--bs-border-strong) !important;
  border-radius: var(--bs-radius-sm) !important;
  padding: 0.52rem 1.05rem !important;
  box-shadow: 0 6px 18px -10px rgba(0, 0, 0, 0.8) !important;
  transition: transform 160ms var(--bs-ease), border-color 160ms var(--bs-ease), background 160ms var(--bs-ease), color 160ms var(--bs-ease) !important;
}

[data-testid="stButton"] > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-1px);
  border-color: var(--bs-celadon) !important;
  background: linear-gradient(180deg, #223B5E 0%, #182C47 100%) !important;
  color: #FFFFFF !important;
}

[data-testid="stButton"] > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stDownloadButton"] > button {
  background: linear-gradient(180deg, #8BC0B0 0%, #6DA394 100%) !important;
  color: #0B1325 !important;
  border-color: rgba(244, 241, 234, 0.35) !important;
}

[data-testid="stButton"] > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
[data-testid="stDownloadButton"] > button:hover {
  background: linear-gradient(180deg, #A9CDBE 0%, #7FB3A4 100%) !important;
  color: #080E1C !important;
  border-color: var(--bs-stone) !important;
}

[data-testid="stDownloadButton"] > button p {
  color: #0B1325 !important;
  font-weight: 700 !important;
}

[data-testid="stButton"] > button:focus-visible,
[data-testid="stDownloadButton"] > button:focus-visible {
  outline: 2px solid var(--bs-gold) !important;
  outline-offset: 2px !important;
}

/* ---- Inputs, Selects, Multiselect, TextArea (forced dark even in light OS) ---- */
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
  background-color: var(--bs-surface) !important;
  color: var(--bs-stone) !important;
  border: 1px solid var(--bs-border) !important;
  border-radius: var(--bs-radius-sm) !important;
  transition: border-color 150ms var(--bs-ease), box-shadow 150ms var(--bs-ease) !important;
}

[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--bs-sage) !important;
  box-shadow: 0 0 0 2px rgba(127, 179, 164, 0.22) !important;
}

[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div {
  color: var(--bs-stone) !important;
  -webkit-text-fill-color: var(--bs-stone) !important;
  font-family: var(--bs-font-sans) !important;
}

[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
  color: var(--bs-text-subtle) !important;
  -webkit-text-fill-color: var(--bs-text-subtle) !important;
}

/* Number input +/- buttons */
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {
  background-color: var(--bs-surface-elev) !important;
  color: var(--bs-celadon) !important;
  border-color: var(--bs-border) !important;
}

[data-testid="stNumberInputStepDown"]:hover,
[data-testid="stNumberInputStepUp"]:hover {
  background-color: rgba(169, 205, 190, 0.16) !important;
  color: var(--bs-stone) !important;
}

/* Selectbox & Multiselect dropdown popover (portaled under body) */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {
  background-color: #101D32 !important;
  border: 1px solid var(--bs-border-strong) !important;
  border-radius: var(--bs-radius-sm) !important;
  box-shadow: 0 18px 40px -12px rgba(0, 0, 0, 0.85) !important;
  color: var(--bs-stone) !important;
}

[role="option"] {
  background-color: transparent !important;
  color: var(--bs-stone) !important;
  font-family: var(--bs-font-sans) !important;
  font-size: 0.85rem !important;
}

[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background-color: rgba(127, 179, 164, 0.22) !important;
  color: #FFFFFF !important;
}

/* Multiselect chips */
[data-baseweb="tag"] {
  background-color: rgba(127, 179, 164, 0.20) !important;
  border: 1px solid rgba(169, 205, 190, 0.36) !important;
  border-radius: 6px !important;
  color: var(--bs-stone) !important;
}

[data-baseweb="tag"] span {
  color: var(--bs-stone) !important;
  font-size: 0.75rem !important;
  font-weight: 600 !important;
}

[data-baseweb="tag"] svg {
  fill: var(--bs-celadon) !important;
}

/* ---- Sliders ---- */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  background-color: var(--bs-gold) !important;
  border: 2px solid var(--bs-ink) !important;
  box-shadow: 0 0 0 3px rgba(242, 181, 58, 0.24) !important;
}

[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
[data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {
  color: var(--bs-celadon) !important;
  font-family: var(--bs-font-sans) !important;
  font-variant-numeric: tabular-nums !important;
  font-size: 0.75rem !important;
}

/* ---- Checkbox & Toggle ---- */
[data-testid="stCheckbox"] label span[data-baseweb="checkbox"] > span {
  background-color: var(--bs-surface) !important;
  border-color: var(--bs-border-strong) !important;
}

[data-testid="stCheckbox"] label input:checked + span,
[data-testid="stCheckbox"] [aria-checked="true"] {
  background-color: var(--bs-sage) !important;
  border-color: var(--bs-celadon) !important;
}

/* ---- File Uploader ---- */
[data-testid="stFileUploaderDropzone"] {
  background: var(--bs-glass) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border: 1.5px dashed rgba(169, 205, 190, 0.42) !important;
  border-radius: var(--bs-radius-md) !important;
  padding: 1.35rem 1.25rem !important;
  transition: border-color 180ms var(--bs-ease), background-color 180ms var(--bs-ease) !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--bs-gold) !important;
  background: rgba(19, 34, 56, 0.78) !important;
}

[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderFileName"] {
  color: var(--bs-stone) !important;
}

[data-testid="stFileUploaderDropzone"] small {
  color: var(--bs-text-muted) !important;
}

[data-testid="stFileUploaderDropzone"] button {
  background: var(--bs-surface-elev) !important;
  color: var(--bs-celadon) !important;
  border: 1px solid var(--bs-border-strong) !important;
  border-radius: var(--bs-radius-sm) !important;
  font-weight: 600 !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
  background: rgba(127, 179, 164, 0.22) !important;
  color: var(--bs-stone) !important;
}

/* ---- Expanders ---- */
[data-testid="stExpander"] {
  background: var(--bs-glass) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border: 1px solid var(--bs-border) !important;
  border-radius: var(--bs-radius-md) !important;
  overflow: hidden !important;
  margin-top: 0.9rem !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
  background: transparent !important;
  color: var(--bs-stone) !important;
  font-family: var(--bs-font-sans) !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
}

[data-testid="stExpander"] summary:hover {
  background: rgba(169, 205, 190, 0.08) !important;
}

[data-testid="stExpander"] svg {
  fill: var(--bs-celadon) !important;
  color: var(--bs-celadon) !important;
}

[data-testid="stExpanderDetails"] {
  border-top: 1px solid var(--bs-border) !important;
  padding: 1.05rem 1.15rem !important;
  background: rgba(11, 19, 37, 0.45) !important;
}

/* ---- Forms ---- */
[data-testid="stForm"] {
  background: var(--bs-glass) !important;
  backdrop-filter: blur(12px) !important;
  border: 1px solid var(--bs-border) !important;
  border-radius: var(--bs-radius-md) !important;
  padding: 1.25rem 1.35rem !important;
}

/* ---- Tabs ---- */
[data-testid="stTabs"] [role="tablist"] {
  border-bottom: 1px solid var(--bs-border) !important;
  gap: 0.4rem !important;
}

[data-testid="stTabs"] button[role="tab"] {
  background: transparent !important;
  color: var(--bs-text-muted) !important;
  font-family: var(--bs-font-sans) !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  padding: 0.55rem 0.95rem !important;
  border-bottom: 2px solid transparent !important;
}

[data-testid="stTabs"] button[role="tab"]:hover {
  color: var(--bs-stone) !important;
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--bs-stone) !important;
  border-bottom: 2px solid var(--bs-gold) !important;
}

/* ---- Export / Action Panels on Downloads ---- */
.bs-action-card {
  background: var(--bs-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--bs-border);
  border-radius: var(--bs-radius-md);
  padding: 1.15rem 1.3rem 1.05rem 1.3rem;
  margin-bottom: 0.85rem;
  box-shadow: var(--bs-shadow-panel);
}

.bs-action-tag {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: var(--bs-gold);
}

.bs-action-title {
  font-family: var(--bs-font-display);
  font-size: 1.2rem;
  color: var(--bs-stone);
  margin: 0.28rem 0 0.24rem 0;
}

.bs-action-desc {
  font-size: 0.84rem;
  color: var(--bs-text-muted);
  margin: 0;
  line-height: 1.48;
}

/* ---- Sidebar footnote ---- */
.bs-sidebar-foot {
  margin-top: 1.4rem;
  padding-top: 0.85rem;
  border-top: 1px solid var(--bs-border);
  font-size: 0.72rem;
  line-height: 1.45;
  color: var(--bs-text-subtle);
}

/* ---- Subtle scrollbar ---- */
::-webkit-scrollbar {
  width: 8px;
  height: 8px;
}
::-webkit-scrollbar-track {
  background: #091020;
}
::-webkit-scrollbar-thumb {
  background: rgba(169, 205, 190, 0.28);
  border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover {
  background: rgba(169, 205, 190, 0.45);
}
</style>
"""


# ---------------------------------------------------------------------------
# Pure HTML/Markdown presentation helpers (no JS, no computations)
# ---------------------------------------------------------------------------
def _page_header(eyebrow, title, subtitle=None):
    sub_html = f'<p class="bs-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="bs-page-header">
          <div class="bs-eyebrow">{eyebrow}</div>
          <h1 class="bs-title">{title}</h1>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label, value, detail=None, accent="sage"):
    accent_cls = f" bs-kpi-card--{accent}" if accent in ("gold", "celadon") else ""
    detail_html = f'<div class="bs-kpi-detail">{detail}</div>' if detail else ""
    st.markdown(
        f"""
        <div class="bs-kpi-card{accent_cls}">
          <div class="bs-kpi-label">{label}</div>
          <div class="bs-kpi-value">{value}</div>
          {detail_html}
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
    items = "".join(
        f'<span class="bs-legend-item">'
        f'<span class="bs-swatch" style="background:{GROUP_COLORS[name]};"></span>'
        f'{name}</span>'
        for name in GROUPS
    )
    st.markdown(
        f'<div class="bs-legend-strip">'
        f'<span class="bs-legend-title">Smoking group key</span>{items}</div>',
        unsafe_allow_html=True,
    )


def _empty_state(title, body):
    st.markdown(
        f"""
        <div class="bs-empty-state">
          <p class="bs-empty-title">{title}</p>
          <p class="bs-empty-body">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_brand(using_custom):
    status_cls = "bs-status-pill bs-status-pill--custom" if using_custom else "bs-status-pill"
    status_txt = "Custom CSV active" if using_custom else "Default · NHANES 2011–12"
    st.sidebar.markdown(
        f"""
        <div class="bs-brand">
          <div class="bs-brand-top">
            <span class="bs-brand-mark" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none"
                   stroke="#A9CDBE" stroke-width="1.8" stroke-linecap="round"
                   stroke-linejoin="round">
                <path d="M12 3v9"/>
                <path d="M12 12c-1.8 0-3.2 1.2-3.9 3.1C7.4 17 6.3 20 4.5 20c-1.4 0-2.1-1.3-2-3.3.1-2.5 1.1-5.6 2.8-7.4C6.6 8 8 8 9.2 9.4"/>
                <path d="M12 12c1.8 0 3.2 1.2 3.9 3.1.7 1.9 1.8 4.9 3.6 4.9 1.4 0 2.1-1.3 2-3.3-.1-2.5-1.1-5.6-2.8-7.4C17.4 8 16 8 14.8 9.4"/>
              </svg>
            </span>
            <div>
              <div class="bs-brand-name">BreatheScope</div>
              <div class="bs-brand-sub">Lung-Function Analytics</div>
            </div>
          </div>
          <div class="{status_cls}">
            <span class="bs-status-dot"></span>
            <span>{status_txt}</span>
          </div>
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
    _page_header(
        "Dataset Ingestion · Quality Audit",
        "Data Upload and Quality",
        "Import a cleaned or raw merged NHANES CSV, inspect completeness, or restore the default 2011–2012 cohort.",
    )

    with st.container():
        file = st.file_uploader("Upload a cleaned or merged NHANES CSV", type="csv")
        btn_left, btn_right, _spacer = st.columns([1.2, 1.4, 2.4])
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

    _section_label("Dataset health summary", "Active session data")
    for column, (label, value, detail, accent) in zip(st.columns(3), [
            ("Records", len(data), "Eligible participant rows", "celadon"),
            ("Missing values", int(data.isna().sum().sum()), "Total empty cells across columns", "gold"),
            ("Duplicate rows", int(data.duplicated().sum()), "Exact duplicate observations", "sage")]):
        with column:
            _kpi_card(label, f"{value:,}", detail, accent=accent)

    left_tbl, right_tbl = st.columns([1, 2.1])
    with left_tbl:
        _section_label("Missing values by column")
        st.dataframe(data.isna().sum().rename("missing"), use_container_width=True)
    with right_tbl:
        _section_label("Preview", "First 10 records")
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
    _page_header(
        "NHANES 2011–2012 · Cohort Overview",
        "BreatheScope: Smoking History and Lung-Function Analytics",
        "Comparative exploration of spirometry measurements across never, former, and current smoking histories.",
    )
    st.info("Educational exploration of NHANES 2011-2012. "
            "Not for diagnosis or causal conclusions.")
    if data.empty:
        _empty_state(
            "No matching participants",
            "Broaden the age range, smoking groups, sex, or race/ethnicity filters in the sidebar to inspect records.",
        )
        st.warning("No participants match the filters.")
        return

    _section_label("Cohort snapshot", "Filtered sample")
    first, second, third = st.columns(3)
    with first:
        _kpi_card("Participants", f"{len(data):,}", "Matching active sidebar filters", accent="celadon")
    with second:
        _kpi_card("Mean FEV1", f"{data['fev1'].mean():,.0f} mL", "Forced expiratory volume in 1 s", accent="sage")
    with third:
        _kpi_card("Mean FEV1/FVC", f"{(data['fev1'] / data['fvc']).mean():.3f}", "Airflow ratio across filtered cohort", accent="gold")

    _group_legend()
    _section_label("Participant preview", "First 10 filtered rows")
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
    fig.tight_layout(pad=1.35)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def charts_page(data):
    _page_header(
        "Exploratory Analysis · Spirometry",
        "Smoking-Group Exploration",
        "Distribution, spread, and age-related patterns in FEV1 across smoking history cohorts.",
    )
    _group_legend()

    ctrl_col, _ = st.columns([2, 3])
    with ctrl_col:
        outliers = st.checkbox("Show outliers on box plot", value=True)

    groups = {name: data[data["smoking_group"] == name] for name in GROUPS}
    groups = {name: rows for name, rows in groups.items() if len(rows)}
    if not groups:
        _empty_state(
            "No participants to plot",
            "Adjust the sidebar filters to include at least one smoking group with matching observations.",
        )
        st.warning("No participants match the filters.")
        return

    colors = GROUP_COLORS
    left, right = st.columns(2, gap="medium")

    with left:
        with st.container():
            st.markdown('<span class="bs-stone-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.bar(
                    name, len(rows),
                    color=colors[name],
                    edgecolor=INK_DEEP,
                    linewidth=0.6,
                    width=0.58,
                    label=name,
                )
            ax.grid(axis="x", visible=False)
            show(fig, ax, "Participants by smoking group",
                 "Smoking group", "Participants")

        with st.container():
            st.markdown('<span class="bs-stone-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            boxes = ax.boxplot(
                [rows["fev1"] for rows in groups.values()],
                showfliers=outliers,
                patch_artist=True,
                widths=0.52,
                medianprops={"color": INK_DEEP, "linewidth": 1.8},
                whiskerprops={"color": "#46556B", "linewidth": 1.1},
                capprops={"color": "#46556B", "linewidth": 1.1},
                flierprops={"marker": "o", "markersize": 3.2,
                            "markerfacecolor": "#6B788C",
                            "markeredgecolor": "none", "alpha": 0.45},
            )
            for name, box in zip(groups, boxes["boxes"]):
                box.set_facecolor(colors[name])
                box.set_edgecolor(INK_DEEP)
                box.set_linewidth(0.8)
                box.set_alpha(0.92)
                box.set_label(name)
            ax.set_xticks(range(1, len(groups) + 1), list(groups))
            ax.grid(axis="x", visible=False)
            show(fig, ax, "FEV1 by smoking group", "Smoking group", "FEV1 (mL)")

    with right:
        with st.container():
            st.markdown('<span class="bs-stone-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            ax.hist(
                [rows["fev1"] for rows in groups.values()],
                bins=30,
                stacked=True,
                label=list(groups),
                color=[colors[name] for name in groups],
                edgecolor=STONE,
                linewidth=0.35,
            )
            ax.grid(axis="x", visible=False)
            show(fig, ax, "FEV1 distribution", "FEV1 (mL)", "Participants")

        with st.container():
            st.markdown('<span class="bs-stone-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.scatter(
                    rows["age"], rows["fev1"],
                    s=14, alpha=0.58,
                    color=colors[name],
                    edgecolors="none",
                    label=name,
                )
            show(fig, ax, "Age vs FEV1", "Age (years)", "FEV1 (mL)")

    results = LungAnalyzer().analyze(pd.concat(groups.values()))
    _section_label("Statistical tables", "Computed via LungAnalyzer")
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
    _page_header(
        "Exports · Reproducible Outputs",
        "Downloads",
        "Export the currently filtered participant dataset or the trained model evaluation summary.",
    )
    left, right = st.columns(2, gap="medium")

    with left:
        st.markdown(
            f"""
            <div class="bs-action-card">
              <div class="bs-action-tag">CSV Export</div>
              <div class="bs-action-title">Filtered cleaned dataset</div>
              <p class="bs-action-desc">Includes {len(data):,} participant rows matching the active sidebar filters, ready for external analysis.</p>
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
                <div class="bs-action-card">
                  <div class="bs-action-tag">JSON Export</div>
                  <div class="bs-action-title">Evaluation summary</div>
                  <p class="bs-action-desc">Structured export pairing the filtered record count with model evaluation metrics.</p>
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
            _empty_state(
                "Model summary unavailable",
                "Load or train the evaluation model to enable JSON metrics export.",
            )


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    using_custom = st.session_state.get("data") is not None
    _render_sidebar_brand(using_custom)

    page = st.sidebar.radio("Page", [
        "Overview", "Data Upload and Quality", "Smoking-Group Exploration",
        "Model Results", "Prediction", "Downloads"])

    foot_html = (
        '<div class="bs-sidebar-foot">Educational analysis of NHANES 2011–2012. '
        'Not intended for clinical diagnosis.</div>'
    )

    if page == "Model Results":
        st.sidebar.markdown(foot_html, unsafe_allow_html=True)
        st.markdown('<div class="bs-eyebrow">Model Evaluation · NHANES 2011–2012</div>', unsafe_allow_html=True)
        render_model_results()
        return
    if page == "Prediction":
        st.sidebar.markdown(foot_html, unsafe_allow_html=True)
        st.markdown('<div class="bs-eyebrow">Interactive Predictor · FEV1 Estimation</div>', unsafe_allow_html=True)
        render_prediction_form()
        return

    try:
        data = st.session_state.get("data")
        data = load_default() if data is None else data
    except FileNotFoundError:
        st.sidebar.markdown(foot_html, unsafe_allow_html=True)
        st.error(f"Default dataset not found: {DATA_PATH}")
        return

    if page == "Data Upload and Quality":
        st.sidebar.markdown(foot_html, unsafe_allow_html=True)
        upload_page(data)
        return
    filtered = filter_data(data)
    st.sidebar.markdown(foot_html, unsafe_allow_html=True)
    if page == "Overview":
        overview_page(filtered)
    elif page == "Smoking-Group Exploration":
        charts_page(filtered)
    else:
        downloads_page(filtered)


if __name__ == "__main__":
    main()
