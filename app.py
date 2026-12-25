"""BreatheScope Streamlit app — functional edition with glassmorphism styling.
Run with: streamlit run app.py
"""

import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from DataToolkit import data_cleaner, data_validator
from DataToolkit.backend import LungAnalyzer
from DataToolkit.config import COLUMN_MAPPING
from DataToolkit.exceptions import DataToolkitError
from DataToolkit.model import RACE_ETHNICITY
from entry_forms import render_entry
from model_pages import (
    DATA_PATH,
    load_model,
    render_model_results,
    render_prediction_form,
)

st.set_page_config(
    page_title="BreatheScope",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# THEME + GLASSMORPHISM DESIGN
# ---------------------------------------------------------------------
if "bs_theme" not in st.session_state:
    st.session_state.bs_theme = "Light"

DARK = st.session_state.bs_theme == "Dark"
SAND = "#DFBFA0"
TERRACOTTA = "#7A3E28"
COBALT = "#0c45b0"

if DARK:
    BG = "#211A17"
    BG_END = "#34231D"
    SIDEBAR = "#2A1D19"
