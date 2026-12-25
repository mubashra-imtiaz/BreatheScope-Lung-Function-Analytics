"""BreatheScope Streamlit app (run: streamlit run app.py)."""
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

# Fixed smoking-group palette: Never = sage, Former = indigo, Current = gold
GROUP_COLORS = {
    "Never smoker": "#7FB3A4",
    "Former smoker": "#1E3A5F",
    "Current smoker": "#F2B53A",
}

STONE_BG = "#F4F1EA"
INK = "#0B1325"
INDIGO_PANEL = "#132238"
CELADON = "#A9CDBE"
GOLD = "#F2B53A"
MUTED_ON_DARK = "#C9D3DF"

# Matplotlib rcParams configured once (reset-safe snapshot for cleanup if needed)
_BASE_RCPARAMS = plt.rcParams.copy()


def _apply_matplotlib_theme():
    plt.rcParams.update({
        "figure.facecolor": STONE_BG,
        "figure.edgecolor": STONE_BG,
        "axes.facecolor": STONE_BG,
        "axes.edgecolor": "#C7C2B6",
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelsize": 10.5,
        "axes.labelpad": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#CFC9BC",
        "grid.linestyle": ":",
        "grid.linewidth": 0.8,
        "xtick.color": "#2E3A4B",
        "ytick.color": "#2E3A4B",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    })


_apply_matplotlib_theme()


def _inject_theme_css():
    """Force dark Indigo/Celadon/Gold theme with stone data cards (Streamlit >= 1.38)."""
    st.markdown(
        """
        <style>
        /* BreatheScope CSS — targets Streamlit >= 1.38 data-testid selectors */
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --bs-bg: #0B1325;
            --bs-panel: #132238;
            --bs-celadon: #A9CDBE;
            --bs-sage: #7FB3A4;
            --bs-gold: #F2B53A;
            --bs-stone: #F4F1EA;
            --bs-ink: #0B1325;
            --bs-heading: #F4F1EA;
            --bs-body: #C9D3DF;
            --bs-hairline: rgba(169, 205, 190, 0.16);
            --bs-hairline-strong: rgba(169, 205, 190, 0.28);
            --bs-stone-border: #DDD7C9;
            --bs-radius: 14px;
            --bs-ease: cubic-bezier(0.22, 1, 0.36, 1);
        }

        @keyframes bsFadeIn {
            from { opacity: 0; transform: translateY(4px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important;
                transition-duration: 0.01ms !important;
            }
        }

        /* Keep header & sidebar collapse arrow intact */
        [data-testid="stHeader"] {
            background: rgba(11, 19, 37, 0.72) !important;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-bottom: 1px solid var(--bs-hairline);
        }

        [data-testid="stApp"] {
            background:
                radial-gradient(900px 520px at 8% 0%, rgba(169, 205, 190, 0.09), transparent 60%),
                radial-gradient(700px 420px at 92% 8%, rgba(19, 34, 56, 0.85), transparent 65%),
                var(--bs-bg) !important;
            color: var(--bs-body) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color-scheme: dark;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 1280px;
            padding-top: 2.25rem;
            padding-bottom: 3.5rem;
            animation: bsFadeIn 240ms var(--bs-ease) both;
        }

        /* Typography hierarchy */
        [data-testid="stApp"] h1,
        [data-testid="stApp"] h2,
        [data-testid="stApp"] h3 {
            font-family: 'Fraunces', Georgia, serif !important;
            color: var(--bs-heading) !important;
            letter-spacing: -0.015em;
            font-weight: 500 !important;
        }

        [data-testid="stApp"] p,
        [data-testid="stApp"] label,
        [data-testid="stApp"] .stMarkdown {
            color: var(--bs-body);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Page header block */
        .bs-page-header {
            margin-bottom: 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--bs-hairline);
        }
        .bs-eyebrow {
            font-family: 'Inter', sans-serif;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--bs-celadon);
            margin-bottom: 8px;
        }
        .bs-page-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(1.75rem, 2.6vw, 2.35rem);
            line-height: 1.15;
            font-weight: 500;
            color: var(--bs-heading);
            margin: 0 0 8px 0;
        }
        .bs-page-subtitle {
            font-size: 0.95rem;
            color: var(--bs-body);
            margin: 0;
            max-width: 68ch;
        }

        /* Glass sidebar */
        [data-testid="stSidebar"] {
            background: rgba(19, 34, 56, 0.78) !important;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border-right: 1px solid var(--bs-hairline-strong) !important;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.5rem;
        }

        .bs-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0 4px 18px 4px;
            margin-bottom: 16px;
            border-bottom: 1px solid var(--bs-hairline);
        }
        .bs-brand-mark {
            font-size: 1.25rem;
            line-height: 1;
        }
        .bs-brand-name {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.35rem;
            font-weight: 600;
            color: var(--bs-heading);
            letter-spacing: -0.01em;
        }
        .bs-brand-tag {
            font-size: 10px;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--bs-celadon);
        }

        /* Sidebar navigation radio styling */
        [data-testid="stSidebar"] [data-testid="stRadio"] > label {
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: var(--bs-celadon) !important;
            margin-bottom: 8px;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
            gap: 4px;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
            background: transparent;
            border: 1px solid transparent;
            border-left: 2px solid transparent;
            border-radius: 10px;
            padding: 8px 12px;
            color: var(--bs-body) !important;
            transition: background-color 180ms var(--bs-ease), border-color 180ms var(--bs-ease), transform 180ms var(--bs-ease);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
            background: rgba(169, 205, 190, 0.08);
            border-color: var(--bs-hairline);
            transform: translateX(2px);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
            background: rgba(242, 181, 58, 0.10);
            border-color: rgba(242, 181, 58, 0.30);
            border-left: 3px solid var(--bs-gold);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p,
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) span {
            color: var(--bs-gold) !important;
            font-weight: 600;
        }

        /* Sidebar status & disclaimer footer */
        .bs-sidebar-footer {
            margin-top: 24px;
            padding: 14px;
            border-radius: var(--bs-radius);
            background: rgba(11, 19, 37, 0.55);
            border: 1px solid var(--bs-hairline);
            font-size: 12px;
            line-height: 1.5;
            color: var(--bs-body);
        }
        .bs-status-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
            font-variant-numeric: tabular-nums;
        }
        .bs-status-label {
            color: var(--bs-celadon);
            font-size: 10.5px;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-weight: 600;
        }
        .bs-status-val {
            color: var(--bs-heading);
            font-weight: 600;
        }

        /* Glass KPI metric cards */
        [data-testid="stMetric"] {
            background: rgba(19, 34, 56, 0.62) !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid var(--bs-hairline-strong) !important;
            border-top: 2px solid var(--bs-gold) !important;
            border-radius: var(--bs-radius) !important;
            padding: 18px 20px !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
            transition: transform 180ms var(--bs-ease), border-color 180ms var(--bs-ease);
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(169, 205, 190, 0.42) !important;
            border-top-color: var(--bs-gold) !important;
        }
        [data-testid="stMetricLabel"] {
            color: var(--bs-celadon) !important;
            font-size: 11px !important;
            font-weight: 600 !important;
            letter-spacing: 0.12em !important;
            text-transform: uppercase !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--bs-gold) !important;
            font-family: 'Fraunces', Georgia, serif !important;
            font-size: 1.85rem !important;
            font-weight: 600 !important;
            font-variant-numeric: tabular-nums;
        }

        /* Buttons & Download Buttons */
        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-secondary"],
        [data-testid="stDownloadButton"] button,
        button[kind="primary"],
        button[kind="secondary"] {
            background: var(--bs-gold) !important;
            color: var(--bs-ink) !important;
            border: 1px solid rgba(242, 181, 58, 0.85) !important;
            border-radius: var(--bs-radius) !important;
            font-family: 'Inter', sans-serif !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.1rem !important;
            transition: transform 180ms var(--bs-ease), box-shadow 180ms var(--bs-ease), filter 180ms var(--bs-ease) !important;
        }
        [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stDownloadButton"] button:hover,
        button[kind="primary"]:hover,
        button[kind="secondary"]:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 20px rgba(242, 181, 58, 0.24) !important;
            filter: brightness(1.04) !important;
        }
        [data-testid="stBaseButton-primary"] *,
        [data-testid="stBaseButton-secondary"] *,
        [data-testid="stDownloadButton"] button * {
            color: var(--bs-ink) !important;
        }

        /* Inputs, Selectboxes, Multiselects, Sliders, Checkboxes */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div {
            background-color: var(--bs-panel) !important;
            border: 1px solid var(--bs-hairline-strong) !important;
            border-radius: var(--bs-radius) !important;
            color: var(--bs-heading) !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] input,
        [data-baseweb="input"] input {
            color: var(--bs-heading) !important;
        }
        [data-baseweb="tag"] {
            background-color: rgba(127, 179, 164, 0.22) !important;
            border: 1px solid rgba(169, 205, 190, 0.45) !important;
            border-radius: 8px !important;
        }
        [data-baseweb="tag"] span {
            color: var(--bs-heading) !important;
        }

        /* Dropdown popovers & menus */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[role="listbox"],
        li[role="option"] {
            background-color: var(--bs-panel) !important;
            color: var(--bs-heading) !important;
            border-color: var(--bs-hairline-strong) !important;
        }
        li[role="option"]:hover,
        li[aria-selected="true"] {
            background-color: rgba(242, 181, 58, 0.16) !important;
            color: var(--bs-gold) !important;
        }

        /* Slider accents */
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: var(--bs-body) !important;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stSlider"] div[role="slider"] {
            background-color: var(--bs-gold) !important;
            border: 2px solid var(--bs-ink) !important;
        }

        /* Checkbox */
        [data-testid="stCheckbox"] span {
            color: var(--bs-body) !important;
        }

        /* File uploader dropzone */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(19, 34, 56, 0.65) !important;
            border: 1px dashed rgba(169, 205, 190, 0.38) !important;
            border-radius: var(--bs-radius) !important;
            color: var(--bs-body) !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: var(--bs-gold) !important;
            color: var(--bs-ink) !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }

        /* Expanders */
        [data-testid="stExpander"] {
            background: rgba(19, 34, 56, 0.55) !important;
            border: 1px solid var(--bs-hairline) !important;
            border-radius: var(--bs-radius) !important;
            overflow: hidden;
        }
        [data-testid="stExpander"] summary {
            color: var(--bs-heading) !important;
            font-weight: 500;
        }

        /* Tabs */
        [data-testid="stTabs"] [role="tablist"] {
            gap: 8px;
            border-bottom: 1px solid var(--bs-hairline);
        }
        [data-testid="stTabs"] button[role="tab"] {
            color: var(--bs-body) !important;
            border-radius: 10px 10px 0 0;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: var(--bs-gold) !important;
            border-bottom: 2px solid var(--bs-gold) !important;
        }

        /* Alerts & callouts (calm, never neon) */
        [data-testid="stAlert"] {
            background: rgba(19, 34, 56, 0.72) !important;
            backdrop-filter: blur(12px);
            border: 1px solid var(--bs-hairline-strong) !important;
            border-left: 3px solid var(--bs-celadon) !important;
            border-radius: var(--bs-radius) !important;
            color: var(--bs-heading) !important;
        }
        [data-testid="stAlert"] * {
            color: var(--bs-heading) !important;
        }

        /* Tooltips */
        [data-testid="stTooltipContent"],
        div[role="tooltip"] {
            background-color: var(--bs-panel) !important;
            color: var(--bs-heading) !important;
            border: 1px solid var(--bs-hairline-strong) !important;
            border-radius: 10px !important;
        }

        /* Stone cards for charts & tables (canvas-rendered dataframes stay inside a crisp stone frame) */
        .bs-stone-card {
            background: var(--bs-stone);
            color: var(--bs-ink);
            border: 1px solid var(--bs-stone-border);
            border-radius: var(--bs-radius);
            padding: 18px 20px 12px 20px;
            margin-bottom: 16px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.16);
        }
        .bs-stone-card-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.05rem;
            font-weight: 600;
            color: var(--bs-ink);
            margin: 0 0 4px 0;
        }
        .bs-stone-card-note {
            font-family: 'Inter', sans-serif;
            font-size: 0.84rem;
            color: #2B394A;
            margin: 0 0 12px 0;
        }
        [data-testid="stImage"] {
            background: var(--bs-stone);
            border: 1px solid var(--bs-stone-border);
            border-radius: var(--bs-radius);
            padding: 10px;
            overflow: hidden;
        }
        [data-testid="stDataFrame"] {
            background: var(--bs-stone);
            border: 1px solid var(--bs-stone-border);
            border-radius: var(--bs-radius);
            padding: 6px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="bs-page-header">
            <div class="bs-eyebrow">{eyebrow}</div>
            <h1 class="bs-page-title">{title}</h1>
            <p class="bs-page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _stone_note(title, note):
    st.markdown(
        f"""
        <div class="bs-stone-card">
            <div class="bs-stone-card-title">{title}</div>
            <div class="bs-stone-card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
        "Dataset Ingestion",
        "Data Upload and Quality",
        "Validate NHANES CSV schemas, inspect completeness, and stage session-only records.",
    )
    file = st.file_uploader("Upload a cleaned or merged NHANES CSV", type="csv")
    btn_col1, btn_col2, _ = st.columns([1, 1, 2])
    with btn_col1:
        if file and st.button("Use this file"):
            try:
                st.session_state.data = prepare_upload(file)
                st.rerun()
            except (DataToolkitError, ValueError, KeyError) as error:
                st.error(f"Could not use this file: {error}")
    with btn_col2:
        if st.button("Load the default dataset"):
            st.session_state.pop("data", None)
            st.rerun()

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    for column, (label, value) in zip(st.columns(3), [
            ("Records", len(data)),
            ("Missing values", int(data.isna().sum().sum())),
            ("Duplicate rows", int(data.duplicated().sum()))]):
        column.metric(label, f"{value:,}")

    st.subheader("Missing values by column")
    st.dataframe(data.isna().sum().rename("missing"), use_container_width=True)

    st.subheader("Preview")
    st.dataframe(data.head(10), use_container_width=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    with st.expander("Enter records manually (stored for this session only)"):
        render_entry()


def filter_data(data):
    st.sidebar.markdown(
        "<div class='bs-eyebrow' style='margin-top:16px;'>Filters</div>",
        unsafe_allow_html=True,
    )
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
        "NHANES 2011–2012",
        "BreatheScope: Smoking History and Lung-Function Analytics",
        "Cohort baseline metrics and spirometry records for educational exploration.",
    )
    st.info("Educational exploration of NHANES 2011-2012. "
            "Not for diagnosis or causal conclusions.")
    if data.empty:
        st.warning("No participants match the filters.")
        return
    first, second, third = st.columns(3)
    first.metric("Participants", f"{len(data):,}")
    second.metric("Mean FEV1", f"{data['fev1'].mean():,.0f} mL")
    third.metric("Mean FEV1/FVC", f"{(data['fev1'] / data['fvc']).mean():.3f}")
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.dataframe(data.head(10), use_container_width=True)


def show(fig, ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    fig.tight_layout(pad=1.4)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def charts_page(data):
    _apply_matplotlib_theme()
    _page_header(
        "Exploratory Analysis",
        "Smoking-Group Exploration",
        "Compare participant counts, FEV1 distributions, and age trends across smoking groups.",
    )
    outliers = st.checkbox("Show outliers on box plot", value=True)
    groups = {name: data[data["smoking_group"] == name] for name in GROUPS}
    groups = {name: rows for name, rows in groups.items() if len(rows)}
    if not groups:
        st.warning("No participants match the filters.")
        return

    left, right = st.columns(2, gap="large")

    with left:
        _stone_note(
            "Participants by smoking group",
            "Group sizes reflect the active sidebar filters; compare distributions alongside counts.",
        )
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        for name, rows in groups.items():
            ax.bar(
                name,
                len(rows),
                width=0.55,
                color=GROUP_COLORS[name],
                edgecolor=INK,
                linewidth=0.6,
                label=name,
            )
        show(fig, ax, "Participants by smoking group",
             "Smoking group", "Participants")

        _stone_note(
            "FEV1 by smoking group",
            "Median lines and interquartile boxes show central spirometry differences across groups.",
        )
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        boxes = ax.boxplot(
            [rows["fev1"] for rows in groups.values()],
            widths=0.5,
            showfliers=outliers,
            patch_artist=True,
            medianprops=dict(color=INK, linewidth=1.8),
            whiskerprops=dict(color="#2E3A4B", linewidth=1.1),
            capprops=dict(color="#2E3A4B", linewidth=1.1),
            flierprops=dict(marker="o", markersize=3.5, markerfacecolor="#2E3A4B", alpha=0.45),
        )
        for name, box in zip(groups, boxes["boxes"]):
            box.set_facecolor(GROUP_COLORS[name])
            box.set_edgecolor(INK)
            box.set_linewidth(0.8)
            box.set_label(name)
        ax.set_xticks(range(1, len(groups) + 1), list(groups))
        show(fig, ax, "FEV1 by smoking group", "Smoking group", "FEV1 (mL)")

    with right:
        _stone_note(
            "FEV1 distribution",
            "Stacked histogram illustrates overall volume spread and overlap across smoking strata.",
        )
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        ax.hist(
            [rows["fev1"] for rows in groups.values()],
            bins=30,
            stacked=True,
            label=list(groups),
            color=[GROUP_COLORS[name] for name in groups],
            edgecolor=STONE_BG,
            linewidth=0.4,
        )
        show(fig, ax, "FEV1 distribution", "FEV1 (mL)", "Participants")

        _stone_note(
            "Age vs FEV1",
            "Scatter points trace lower baseline FEV1 at older ages across the filtered cohort.",
        )
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        for name, rows in groups.items():
            ax.scatter(
                rows["age"],
                rows["fev1"],
                s=14,
                alpha=0.62,
                color=GROUP_COLORS[name],
                edgecolors="none",
                label=name,
            )
        show(fig, ax, "Age vs FEV1", "Age (years)", "FEV1 (mL)")

    results = LungAnalyzer().analyze(pd.concat(groups.values()))
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.subheader("Descriptive statistics")
    st.dataframe(results["statistics"].round(1), use_container_width=True)
    st.subheader("Correlation")
    st.dataframe(results["correlation"].round(2), use_container_width=True)
    st.subheader("Outliers (1.5 x IQR rule)")
    st.dataframe(results["outliers"], use_container_width=True)


def downloads_page(data):
    _page_header(
        "Exports",
        "Downloads",
        "Download the filtered cleaned cohort or the serialized model evaluation summary.",
    )
    st.download_button(
        "Download filtered cleaned data (CSV)",
        data.to_csv(index=False),
        "breathescope_cleaned_data.csv",
        "text/csv",
    )
    model = load_model()
    if model is not None:
        summary = {
            "filtered_records": len(data),
            "model_metrics": model.metrics.to_dict(orient="index"),
        }
        st.download_button(
            "Download evaluation summary (JSON)",
            json.dumps(summary, indent=4),
            "breathescope_summary.json",
            "application/json",
        )


def _render_sidebar_footer(count_text, source_text):
    st.sidebar.markdown(
        f"""
        <div class="bs-sidebar-footer">
            <div class="bs-status-row">
                <span class="bs-status-label">Dataset</span>
                <span class="bs-status-val">{count_text} · {source_text}</span>
            </div>
            <div>Educational exploration of NHANES 2011–2012. Not for diagnosis or causal claims.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    _inject_theme_css()

    st.sidebar.markdown(
        """
        <div class="bs-brand">
            <span class="bs-brand-mark">🫁</span>
            <div>
                <div class="bs-brand-name">BreatheScope</div>
                <div class="bs-brand-tag">Spirometry Analytics</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Page",
        [
            "Overview",
            "Data Upload and Quality",
            "Smoking-Group Exploration",
            "Model Results",
            "Prediction",
            "Downloads",
        ],
    )

    if page == "Model Results":
        render_model_results()
        _render_sidebar_footer("Model view", "Artifact")
        return
    if page == "Prediction":
        render_prediction_form()
        _render_sidebar_footer("Inference", "Artifact")
        return

    try:
        has_custom = "data" in st.session_state and st.session_state.get("data") is not None
        data = st.session_state.get("data") if has_custom else load_default()
    except FileNotFoundError:
        st.error(f"Default dataset not found: {DATA_PATH}")
        _render_sidebar_footer("0 rows", "Missing")
        return

    source_label = "Uploaded" if has_custom else "Default"

    if page == "Data Upload and Quality":
        upload_page(data)
        _render_sidebar_footer(f"{len(data):,} rows", source_label)
        return

    filtered = filter_data(data)
    _render_sidebar_footer(f"{len(filtered):,} rows", source_label)

    if page == "Overview":
        overview_page(filtered)
    elif page == "Smoking-Group Exploration":
        charts_page(filtered)
    else:
        downloads_page(filtered)


if __name__ == "__main__":
    main()
