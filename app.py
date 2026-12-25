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
    "legend.handlelength":
