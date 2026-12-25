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
    PANEL = "rgba(62, 43, 34, 0.94)"
    PANEL_SOFT = "rgba(77, 52, 40, 0.82)"
    TEXT = "#F7EDE3"
    MUTED = "#D5BCA8"
    BORDER = "rgba(223, 191, 160, 0.25)"
    ACCENT = SAND
    ACCENT_2 = "#6F9BEA"
    GRID = "rgba(223, 191, 160, 0.20)"
    BUTTON_TEXT = "#211A17"
else:
    BG = "#F4E8DC"
    BG_END = "#EAD5C1"
    SIDEBAR = "#E8D0BA"
    PANEL = "rgba(255, 250, 244, 0.94)"
    PANEL_SOFT = "rgba(245, 231, 216, 0.88)"
    TEXT = "#38251E"
    MUTED = "#795D4F"
    BORDER = "rgba(122, 62, 40, 0.20)"
    ACCENT = TERRACOTTA
    ACCENT_2 = COBALT
    GRID = "rgba(122, 62, 40, 0.16)"
    BUTTON_TEXT = "#FFFFFF"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {{
        --sand: #DFBFA0;
        --terracotta: #7A3E28;
        --cobalt: #0c45b0;
        --bs-bg: {BG};
        --bs-sidebar: {SIDEBAR};
        --bs-panel: {PANEL};
        --bs-panel-soft: {PANEL_SOFT};
        --bs-text: {TEXT};
        --bs-muted: {MUTED};
        --bs-border: {BORDER};
        --bs-accent: {ACCENT};
        --bs-accent2: {ACCENT_2};
    }}

    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; color: var(--bs-text); }}
    .stApp {{
        background:
          radial-gradient(ellipse at 90% 0%, rgba(12,69,176,.12), transparent 28%),
          radial-gradient(ellipse at 4% 28%, rgba(122,62,40,.12), transparent 27%),
          linear-gradient(135deg, {BG} 0%, {BG_END} 100%);
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    #MainMenu, footer {{ visibility: hidden; }}
    .block-container {{ max-width: 1460px; padding-top: 2.2rem; padding-bottom: 4rem; }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {SIDEBAR} 0%, {BG} 100%);
        border-right: 1px solid {BORDER};
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.8rem; }}
    [data-testid="stSidebar"] * {{ color: {TEXT}; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {{ display:none; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {{ gap: 5px; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        border: 1px solid transparent; border-radius: 10px;
        padding: 9px 12px; margin: 1px 0; transition: all .18s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: rgba(12,69,176,.10); border-color: rgba(12,69,176,.22);
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
        background: COBALT_{BG}; border-color: rgba(12,69,176,.28);
        box-shadow: inset 3px 0 0 #0c45b0;
    }}

    h1, h2, h3, h4 {{ font-family: 'Manrope', sans-serif; color: var(--bs-text); letter-spacing: -.6px; }}
    p, li, [data-testid="stMarkdownContainer"] {{ color: var(--bs-text); }}
    .bs-brand {{ display:flex; align-items:center; gap:12px; padding:7px 4px 24px; }}
    .bs-brand-mark {{
        width:48px; height:48px; border-radius:14px; display:flex; align-items:center;
        justify-content:center; font-size:24px; background:#0c45b0; color:white;
        box-shadow:0 8px 20px rgba(12,69,176,.22);
    }}
    .bs-brand-name {{ font:800 21px 'Manrope'; letter-spacing:-.8px; color:{TEXT}; }}
    .bs-brand-sub {{ color:{MUTED}; font-size:9px; letter-spacing:1.45px; text-transform:uppercase; }}
    .bs-eyebrow {{
        color:{ACCENT}; text-transform:uppercase; letter-spacing:2.2px;
        font-size:10px; font-weight:800; margin-bottom:9px;
    }}
    .bs-hero {{
        font:800 clamp(30px, 3.2vw, 46px) 'Manrope'; letter-spacing:-1.8px;
        line-height:1.08; color:{TEXT}; margin:0 0 10px;
    }}
    .bs-subtitle {{ color:{MUTED}; font-size:14px; margin-bottom:24px; max-width:760px; }}
    .bs-glass {{
        background:var(--bs-panel); border:1px solid var(--bs-border);
        border-radius:16px; padding:20px 22px;
        box-shadow:0 12px 30px rgba(65,39,26,.07);
        animation:bsIn .35s ease both;
    }}
    .bs-glass-soft {{
        background:var(--bs-panel-soft); border:1px solid var(--bs-border);
        border-radius:14px; padding:16px 18px;
    }}
    .bs-section-title {{ font:800 15px 'Manrope'; color:var(--bs-text); margin-bottom:5px; }}
    .bs-section-note {{ color:var(--bs-muted); font-size:11px; margin-bottom:14px; }}
    .bs-divider {{ height:1px; background:var(--bs-border); margin:18px 0; }}
    @keyframes bsIn {{ from {{ opacity:0; transform:translateY(5px); }} to {{ opacity:1; transform:translateY(0); }} }}

    /* Strong, intentional accent hierarchy */
    div.stButton > button, div.stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {{
        border-radius:9px; border:1px solid #0c45b0;
        background:#0c45b0; color:#fff; font-weight:700;
        padding:.68rem 1.05rem; transition:all .18s ease;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {{
        background:#08388F; border-color:#08388F; color:#fff;
        transform:translateY(-1px); box-shadow:0 8px 18px rgba(12,69,176,.20);
    }}
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {{
        background:var(--bs-panel); border:1px solid var(--bs-border); border-radius:9px;
    }}
    input, textarea {{ color:var(--bs-text) !important; }}
    label, [data-testid="stWidgetLabel"] p {{ color:var(--bs-muted) !important; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border:1px solid var(--bs-border); border-radius:12px; overflow:hidden;
    }}
    [data-testid="stFileUploader"] section {{
        background:var(--bs-panel-soft); border:1px dashed #7A3E28; border-radius:13px;
    }}
    [data-testid="stTabs"] button {{ color:var(--bs-muted); }}
    [data-testid="stTabs"] button[aria-selected="true"] {{
        color:#0c45b0; border-bottom-color:#0c45b0;
    }}
    .stAlert {{ border-radius:11px; border-left-width:4px; }}
    [data-testid="stMetric"] {{
        background:var(--bs-panel); border:1px solid var(--bs-border);
        border-radius:14px; padding:16px 18px;
        box-shadow:0 9px 24px rgba(65,39,26,.06);
        position:relative; overflow:hidden;
    }}
    [data-testid="stMetric"]:after {{
        content:""; position:absolute; left:0; top:0; bottom:0; width:4px;
        background:linear-gradient(180deg, #0c45b0, #7A3E28);
    }}
    [data-testid="stMetricLabel"] p {{ color:var(--bs-muted) !important; font-weight:600; }}
    [data-testid="stMetricValue"] {{ color:var(--bs-text) !important; font-family:'Manrope'; font-weight:800; }}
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
    ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", pad=14)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_facecolor((0, 0, 0, 0))
    fig.patch.set_alpha(0)
    ax.grid(axis="y", alpha=0.24, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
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
        "Never smoker": "#0c45b0",
        "Former smoker": "#DFBFA0",
        "Current smoker": "#7A3E28",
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
