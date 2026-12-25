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
    st.session_state.bs_theme = "Dark"

DARK = st.session_state.bs_theme == "Dark"
if DARK:
    BG = "#071827"
    BG_END = "#142D46"
    SIDEBAR = "#0B2033"
    PANEL = "rgba(19, 43, 63, 0.82)"
    PANEL_SOFT = "rgba(28, 57, 78, 0.70)"
    TEXT = "#F4F8FC"
    MUTED = "#B1C2D2"
    BORDER = "rgba(125, 210, 220, 0.22)"
    ACCENT = "#20BFA9"
    ACCENT_2 = "#B9A5F5"
    AQUA = "#69D8E8"
    CORAL = "#FF8278"
    GRID = "rgba(170, 210, 230, 0.18)"
else:
    BG = "#EAF3F5"
    BG_END = "#DCE8F5"
    SIDEBAR = "#E1EDF2"
    PANEL = "rgba(255, 255, 255, 0.88)"
    PANEL_SOFT = "rgba(248, 251, 255, 0.78)"
    TEXT = "#172F43"
    MUTED = "#536C80"
    BORDER = "rgba(41, 104, 132, 0.20)"
    ACCENT = "#087F78"
    ACCENT_2 = "#8065C9"
    AQUA = "#159EB5"
    CORAL = "#D95F59"
    GRID = "rgba(41, 104, 132, 0.15)"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {{
        --bs-bg: {BG};
        --bs-sidebar: {SIDEBAR};
        --bs-panel: {PANEL};
        --bs-panel-soft: {PANEL_SOFT};
        --bs-text: {TEXT};
        --bs-muted: {MUTED};
        --bs-border: {BORDER};
        --bs-accent: {ACCENT};
        --bs-accent2: {ACCENT_2};
        --bs-aqua: {AQUA};
        --bs-coral: {CORAL};
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
        color: var(--bs-text);
    }}
    .stApp {{
        background:
            radial-gradient(ellipse at 8% 4%, rgba(32,191,169,.25), transparent 32%),
            radial-gradient(ellipse at 88% 10%, rgba(185,165,245,.24), transparent 30%),
            radial-gradient(ellipse at 72% 82%, rgba(105,216,232,.14), transparent 34%),
            linear-gradient(145deg, {BG} 0%, {BG} 48%, {BG_END} 100%);
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    #MainMenu, footer {{ visibility: hidden; }}
    .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {SIDEBAR} 0%, {BG} 100%);
        border-right: 1px solid var(--bs-border);
    }}
    [data-testid="stSidebar"] * {{ color: var(--bs-text); }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        border: 1px solid transparent;
        border-radius: 13px;
        padding: 8px 12px;
        margin: 3px 0;
        transition: all .2s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: rgba(32,191,169,.16);
        border-color: rgba(105,216,232,.34);
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
        background: linear-gradient(110deg, rgba(32,191,169,.22), rgba(185,165,245,.16));
        border-color: rgba(105,216,232,.42);
        box-shadow: inset 3px 0 0 var(--bs-accent);
    }}

    h1, h2, h3, h4 {{
        font-family: 'Manrope', sans-serif;
        color: var(--bs-text);
        letter-spacing: -.5px;
    }}
    p, li, [data-testid="stMarkdownContainer"] {{
        color: var(--bs-text);
    }}
    .bs-brand {{
        display:flex; align-items:center; gap:12px; padding:8px 4px 20px;
    }}
    .bs-brand-mark {{
        width:48px; height:48px; border-radius:16px; display:flex;
        align-items:center; justify-content:center; font-size:25px;
        background:linear-gradient(135deg, rgba(32,191,169,.34), rgba(185,165,245,.34), rgba(105,216,232,.22));
        border:1px solid rgba(105,216,232,.42);
        box-shadow:0 8px 28px rgba(32,191,169,.16);
        box-shadow:0 8px 28px rgba(0,0,0,.16);
    }}
    .bs-brand-name {{
        font:800 21px 'Manrope'; letter-spacing:-.7px; color:var(--bs-text);
    }}
    .bs-brand-sub {{
        color:var(--bs-muted); font-size:9px; letter-spacing:1.6px;
        text-transform:uppercase;
    }}
    .bs-eyebrow {{
        color:var(--bs-accent); text-transform:uppercase; letter-spacing:2px;
        font-size:10px; font-weight:700; margin-bottom:8px;
    }}
    .bs-hero {{
        font:800 clamp(28px, 3vw, 42px) 'Manrope';
        letter-spacing:-1.5px; line-height:1.12; color:var(--bs-text);
        margin:0 0 9px;
    }}
    .bs-subtitle {{ color:var(--bs-muted); font-size:14px; margin-bottom:20px; }}
    .bs-glass {{
        background:var(--bs-panel); border:1px solid var(--bs-border);
        border-radius:20px; padding:20px 21px;
        box-shadow:0 14px 38px rgba(0,0,0,.10), inset 0 1px 0 rgba(255,255,255,.04);
        backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
        animation:bsIn .45s ease both;
    }}
    .bs-glass-soft {{
        background:var(--bs-panel-soft); border:1px solid var(--bs-border);
        border-radius:17px; padding:17px 18px;
        backdrop-filter:blur(14px);
    }}
    .bs-section-title {{
        font:700 16px 'Manrope'; color:var(--bs-text); margin-bottom:5px;
    }}
    .bs-section-note {{ color:var(--bs-muted); font-size:11px; margin-bottom:14px; }}
    .bs-divider {{ height:1px; background:var(--bs-border); margin:17px 0; }}
    @keyframes bsIn {{
        from {{ opacity:0; transform:translateY(7px); }}
        to {{ opacity:1; transform:translateY(0); }}
    }}

    div.stButton > button, div.stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {{
        border-radius:12px; border:1px solid rgba(105,216,232,.48);
        background:linear-gradient(115deg, #087F78 0%, #159EB5 55%, #8065C9 100%);
        color:white; font-weight:700; padding:.62rem 1rem;
        transition:transform .18s ease, box-shadow .18s ease;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {{
        transform:translateY(-2px);
        box-shadow:0 10px 28px rgba(32,191,169,.30);
        border-color:rgba(255,255,255,.55); color:white;
    }}
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {{
        background:var(--bs-panel-soft); border-color:var(--bs-border);
        border-radius:11px;
    }}
    input, textarea {{ color:var(--bs-text) !important; }}
    label, [data-testid="stWidgetLabel"] p {{ color:var(--bs-muted) !important; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border:1px solid var(--bs-border); border-radius:14px; overflow:hidden;
    }}
    [data-testid="stFileUploader"] section {{
        background:var(--bs-panel-soft); border:1px dashed rgba(110,231,210,.42);
        border-radius:16px;
    }}
    [data-testid="stTabs"] button {{ color:var(--bs-muted); }}
    [data-testid="stTabs"] button[aria-selected="true"] {{ color:var(--bs-accent); }}
    .stAlert {{ border-radius:13px; }}
    [data-testid="stMetric"] {{
        background:linear-gradient(145deg, var(--bs-panel), var(--bs-panel-soft));
        border:1px solid var(--bs-border);
        border-radius:17px; padding:15px 17px;
        box-shadow:0 10px 28px rgba(0,0,0,.09), inset 0 1px 0 rgba(255,255,255,.12);
        position:relative; overflow:hidden;
    }}
    [data-testid="stMetricLabel"] p {{ color:var(--bs-muted) !important; }}
    [data-testid="stMetricValue"] {{ color:var(--bs-text) !important; font-family:'Manrope'; }}
    hr {{ border-color:var(--bs-border); }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------
SEX = {1: "Male", 2: "Female"}
GROUPS = ["Never smoker", "Former smoker", "Current smoker"]
REQUIRED = ["age", "sex", "race_ethnicity", "smoking_group", "fev1", "fvc"]


def page_header(kicker, title, subtitle):
    st.markdown(
        f'<div class="bs-eyebrow">{kicker}</div>'
        f'<div class="bs-hero">{title}</div>'
        f'<div class="bs-subtitle">{subtitle}</div>',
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
    page_header(
        "Data ingestion",
        "Data upload & quality.",
        "Bring in NHANES records, review completeness, and inspect the active dataset.",
    )
    with st.container(border=True):
        file = st.file_uploader(
            "Upload a cleaned or merged NHANES CSV",
            type="csv",
        )
        if file and st.button("Use this file", type="primary"):
            try:
                st.session_state.data = prepare_upload(file)
                st.rerun()
            except (DataToolkitError, ValueError, KeyError) as error:
                st.error(f"Could not use this file: {error}")

        if st.button("Load the default dataset"):
            st.session_state.pop("data", None)
            st.rerun()

    st.write("")
    metrics = [
        ("Records", len(data)),
        ("Missing values", int(data.isna().sum().sum())),
        ("Duplicate rows", int(data.duplicated().sum())),
    ]
    cols = st.columns(3)
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, f"{value:,}")

    left, right = st.columns([1, 1.35])
    with left:
        st.markdown('<div class="bs-glass"><div class="bs-section-title">Missing values by column</div><div class="bs-section-note">Null values in the active dataset</div>', unsafe_allow_html=True)
        st.dataframe(data.isna().sum().rename("missing"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="bs-glass"><div class="bs-section-title">Dataset preview</div><div class="bs-section-note">First ten participant records</div>', unsafe_allow_html=True)
        st.dataframe(data.head(10), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("＋ Enter records manually"):
        st.caption("Manually entered records are stored for this session only.")
        render_entry()


def filter_data(data):
    st.sidebar.markdown('<div class="bs-eyebrow">Cohort controls</div>', unsafe_allow_html=True)
    low, high = int(data["age"].min()), int(data["age"].max())
    ages = st.sidebar.slider("Age range", low, high, (low, high))
    groups = st.sidebar.multiselect("Smoking group", GROUPS, default=GROUPS)
    sex = st.sidebar.selectbox(
        "Sex",
        ["All", *SEX],
        format_func=lambda x: SEX.get(x, x),
    )
    race = st.sidebar.selectbox(
        "Race / Ethnicity",
        ["All", *RACE_ETHNICITY],
        format_func=lambda x: RACE_ETHNICITY.get(x, x),
    )
    result = data[
        data["age"].between(*ages)
        & data["smoking_group"].isin(groups)
    ]
    if sex != "All":
        result = result[result["sex"] == sex]
    if race != "All":
        result = result[result["race_ethnicity"] == race]
    return result


def overview_page(data):
    page_header(
        "BreatheScope overview",
        "Understand the cohort.",
        "Smoking history and lung-function analytics from the active NHANES dataset.",
    )
    st.info(
        "Educational exploration of NHANES 2011–2012. "
        "Not for diagnosis or causal conclusions."
    )
    if data.empty:
        st.warning("No participants match the filters.")
        return

    first, second, third = st.columns(3)
    first.metric("Participants", f"{len(data):,}")
    second.metric("Mean FEV₁", f"{data['fev1'].mean():,.0f} mL")
    third.metric(
        "Mean FEV₁/FVC",
        f"{(data['fev1'] / data['fvc']).mean():.3f}",
    )

    st.write("")
    st.markdown('<div class="bs-glass"><div class="bs-section-title">Participant snapshot</div><div class="bs-section-note">A quick look at the filtered cohort</div>', unsafe_allow_html=True)
    st.dataframe(data.head(10), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def show(fig, ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_facecolor((0, 0, 0, 0))
    fig.patch.set_alpha(0)
    ax.grid(axis="y", alpha=0.22, color=GRID)
    if ax.get_legend_handles_labels()[0]:
        legend = ax.legend(frameon=False)
        if legend:
            for text in legend.get_texts():
                text.set_color(TEXT)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def charts_page(data):
    page_header(
        "Exploratory analytics",
        "Smoking-group exploration.",
        "Compare lung-function measurements and descriptive patterns across smoking groups.",
    )
    outliers = st.checkbox("Show outliers on box plot", value=True)
    groups = {name: data[data["smoking_group"] == name] for name in GROUPS}
    groups = {name: rows for name, rows in groups.items() if len(rows)}
    if not groups:
        st.warning("No participants match the filters.")
        return

    colors = {
        "Never smoker": "#20BFA9" if DARK else "#087F78",
        "Former smoker": "#B9A5F5" if DARK else "#8065C9",
        "Current smoker": "#FF8278" if DARK else "#D95F59",
    }
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.bar(name, len(rows), color=colors[name], label=name)
            show(fig, ax, "Participants by smoking group", "Smoking group", "Participants")

            fig, ax = plt.subplots()
            boxes = ax.boxplot(
                [rows["fev1"] for rows in groups.values()],
                showfliers=outliers,
                patch_artist=True,
            )
            for name, box in zip(groups, boxes["boxes"]):
                box.set_facecolor(colors[name])
                box.set_label(name)
            ax.set_xticks(range(1, len(groups) + 1), list(groups))
            show(fig, ax, "FEV₁ by smoking group", "Smoking group", "FEV₁ (mL)")

    with right:
        with st.container(border=True):
            fig, ax = plt.subplots()
            ax.hist(
                [rows["fev1"] for rows in groups.values()],
                bins=30,
                stacked=True,
                label=list(groups),
                color=[colors[name] for name in groups],
            )
            show(fig, ax, "FEV₁ distribution", "FEV₁ (mL)", "Participants")

            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.scatter(
                    rows["age"],
                    rows["fev1"],
                    s=10,
                    alpha=0.5,
                    color=colors[name],
                    label=name,
                )
            show(fig, ax, "Age vs FEV₁", "Age (years)", "FEV₁ (mL)")

    results = LungAnalyzer().analyze(pd.concat(groups.values()))
    st.markdown('<div class="bs-glass"><div class="bs-section-title">Descriptive statistics</div><div class="bs-section-note">Summary statistics for the selected smoking groups</div>', unsafe_allow_html=True)
    st.dataframe(results["statistics"].round(1), use_container_width=True)
    st.markdown('<div class="bs-divider"></div><div class="bs-section-title">Correlation matrix</div>', unsafe_allow_html=True)
    st.dataframe(results["correlation"].round(2), use_container_width=True)
    st.markdown('<div class="bs-divider"></div><div class="bs-section-title">Potential outliers · 1.5 × IQR rule</div>', unsafe_allow_html=True)
    st.dataframe(results["outliers"], use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def downloads_page(data):
    page_header(
        "Export center",
        "Your results, ready to go.",
        "Download the filtered participant dataset and the available model evaluation summary.",
    )
    st.markdown('<div class="bs-glass"><div class="bs-section-title">Dataset export</div><div class="bs-section-note">The export respects the active sidebar filters.</div>', unsafe_allow_html=True)
    st.download_button(
        "Download filtered cleaned data (CSV)",
        data.to_csv(index=False),
        "breathescope_cleaned_data.csv",
        "text/csv",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    model = load_model()
    if model is not None:
        summary = {
            "filtered_records": len(data),
            "model_metrics": model.metrics.to_dict(orient="index"),
        }
        st.write("")
        st.markdown('<div class="bs-glass"><div class="bs-section-title">Model evaluation export</div><div class="bs-section-note">Download model performance metrics as a JSON file.</div>', unsafe_allow_html=True)
        st.download_button(
            "Download evaluation summary (JSON)",
            json.dumps(summary, indent=4),
            "breathescope_summary.json",
            "application/json",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


def main():
    with st.sidebar:
        st.markdown(
            """
            <div class="bs-brand">
                <div class="bs-brand-mark">🫁</div>
                <div>
                    <div class="bs-brand-name">BreatheScope</div>
                    <div class="bs-brand-sub">Lung intelligence platform</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="bs-eyebrow">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Data Upload and Quality",
                "Smoking-Group Exploration",
                "Model Results",
                "Prediction",
                "Downloads",
            ],
            label_visibility="collapsed",
        )
        st.markdown('<div class="bs-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="bs-eyebrow">Appearance</div>', unsafe_allow_html=True)
        theme = st.selectbox(
            "Theme",
            ["Dark", "Light"],
            index=0 if st.session_state.bs_theme == "Dark" else 1,
            label_visibility="collapsed",
        )
        if theme != st.session_state.bs_theme:
            st.session_state.bs_theme = theme
            st.rerun()
        st.caption("Research use only · NHANES 2011–2012")

    if page == "Model Results":
        render_model_results()
        return
    if page == "Prediction":
        render_prediction_form()
        return

    try:
        data = st.session_state.get("data")
        data = load_default() if data is None else data
    except FileNotFoundError:
        st.error(f"Default dataset not found: {DATA_PATH}")
        return

    if page == "Data Upload and Quality":
        upload_page(data)
        return

    filtered = filter_data(data)
    if page == "Overview":
        overview_page(filtered)
    elif page == "Smoking-Group Exploration":
        charts_page(filtered)
    else:
        downloads_page(filtered)


if __name__ == "__main__":
    main()
