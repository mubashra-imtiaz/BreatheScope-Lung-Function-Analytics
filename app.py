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
from model_pages import (
    DATA_PATH,
    load_model,
    render_model_results,
    render_prediction_form,
)

st.set_page_config(
    page_title="BreatheScope · Lung Analytics",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEX = {1: "Male", 2: "Female"}
GROUPS = ["Never smoker", "Former smoker", "Current smoker"]
REQUIRED = ["age", "sex", "race_ethnicity", "smoking_group", "fev1", "fvc"]

PALETTE = {
    "indigo": "#0B1325",
    "indigo_soft": "#13203A",
    "celadon": "#A9CDBE",
    "celadon_deep": "#6FA393",
    "gold": "#F2B53A",
    "ivory": "#F4F6F5",
    "muted": "#9AA8B8",
    "border": "rgba(169, 205, 190, 0.18)",
}

PAGES = [
    "Overview",
    "Data Upload and Quality",
    "Smoking-Group Exploration",
    "Model Results",
    "Prediction",
    "Downloads",
]


def inject_theme() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {PALETTE["ivory"]};
        }}

        .stApp {{
            background:
                radial-gradient(900px 500px at 85% -5%, rgba(242, 181, 58, 0.11), transparent 60%),
                radial-gradient(750px 480px at 15% 0%, rgba(169, 205, 190, 0.12), transparent 55%),
                linear-gradient(180deg, #090F1D 0%, {PALETTE["indigo"]} 55%, #0D172B 100%);
        }}

        #MainMenu, footer {{
            visibility: hidden;
        }}

        /* Frosted glass sidebar */
        [data-testid="stSidebar"] {{
            background: rgba(13, 23, 43, 0.82);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border-right: 1px solid {PALETTE["border"]};
        }}

        [data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 12px;
            padding: 9px 13px;
            margin-bottom: 6px;
            transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
        }}

        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            transform: translateX(3px);
            background: rgba(169, 205, 190, 0.10);
            border-color: rgba(242, 181, 58, 0.45);
        }}

        /* Keep selectbox & popover readable */
        [data-baseweb="select"] > div {{
            background-color: {PALETTE["indigo_soft"]} !important;
            border-color: {PALETTE["border"]} !important;
            border-radius: 12px !important;
        }}
        [data-baseweb="select"] * {{
            color: {PALETTE["ivory"]} !important;
        }}
        [data-baseweb="popover"] ul[role="listbox"],
        [data-baseweb="popover"] li {{
            background-color: {PALETTE["indigo_soft"]} !important;
            color: {PALETTE["ivory"]} !important;
        }}

        /* Editorial hero & cards */
        .bs-hero {{
            background: linear-gradient(135deg, rgba(19, 32, 58, 0.92), rgba(11, 19, 37, 0.96));
            border: 1px solid {PALETTE["border"]};
            border-radius: 20px;
            padding: 28px 32px;
            margin-bottom: 18px;
            box-shadow: 0 20px 45px rgba(0, 0, 0, 0.28);
        }}

        .bs-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: {PALETTE["gold"]};
            background: rgba(242, 181, 58, 0.10);
            border: 1px solid rgba(242, 181, 58, 0.28);
            padding: 5px 12px;
            border-radius: 999px;
            margin-bottom: 12px;
        }}

        .bs-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 36px;
            font-weight: 600;
            line-height: 1.12;
            color: {PALETTE["celadon"]};
            margin: 0 0 8px 0;
        }}

        .bs-subtitle {{
            color: {PALETTE["muted"]};
            font-size: 15px;
            margin: 0;
            max-width: 72ch;
        }}

        .bs-kpi {{
            background: rgba(19, 32, 58, 0.78);
            backdrop-filter: blur(12px);
            border: 1px solid {PALETTE["border"]};
            border-top: 2px solid {PALETTE["gold"]};
            border-radius: 16px;
            padding: 20px 22px;
            transition: transform 0.18s ease, border-color 0.18s ease;
        }}

        .bs-kpi:hover {{
            transform: translateY(-2px);
            border-color: rgba(242, 181, 58, 0.55);
        }}

        .bs-kpi-label {{
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {PALETTE["celadon"]};
            margin-bottom: 6px;
        }}

        .bs-kpi-value {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 30px;
            color: #FFFFFF;
            line-height: 1.15;
        }}

        .bs-kpi-note {{
            font-size: 12.5px;
            color: {PALETTE["muted"]};
            margin-top: 4px;
        }}

        .bs-panel {{
            background: rgba(19, 32, 58, 0.65);
            border: 1px solid {PALETTE["border"]};
            border-radius: 16px;
            padding: 20px 22px;
            margin-bottom: 14px;
        }}

        /* Tactile gold/celadon buttons */
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button {{
            background: linear-gradient(135deg, {PALETTE["gold"]}, #D99B26);
            color: {PALETTE["indigo"]} !important;
            font-weight: 700;
            border: none;
            border-radius: 12px;
            padding: 0.55rem 1.15rem;
            transition: transform 0.14s ease, box-shadow 0.18s ease, filter 0.18s ease;
        }}

        div[data-testid="stButton"] > button:hover,
        div[data-testid="stDownloadButton"] > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 10px 24px rgba(242, 181, 58, 0.24);
            filter: brightness(1.04);
        }}

        div[data-testid="stButton"] > button:active {{
            transform: scale(0.98);
        }}

        /* Error / alert framing */
        div[data-testid="stAlert"] {{
            border-radius: 14px;
            border: 1px solid rgba(169, 205, 190, 0.28);
            background: rgba(19, 32, 58, 0.85);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_matplotlib_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["indigo_soft"],
            "axes.facecolor": PALETTE["indigo"],
            "axes.edgecolor": "rgba(169, 205, 190, 0.28)",
            "axes.labelcolor": PALETTE["ivory"],
            "axes.titlecolor": PALETTE["celadon"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": "rgba(169, 205, 190, 0.12)",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "text.color": PALETTE["ivory"],
        }
    )


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="bs-hero">
            <div class="bs-eyebrow">{eyebrow}</div>
            <h1 class="bs-title">{title}</h1>
            <p class="bs-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items), gap="medium")
    for col, (label, value, note) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="bs-kpi">
                    <div class="bs-kpi-label">{label}</div>
                    <div class="bs-kpi-value">{value}</div>
                    <div class="bs-kpi-note">{note}</div>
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
    render_hero(
        "Ingestion & Audit",
        "Data Upload and Quality",
        "Stage NHANES CSV files, run schema validation, and inspect completeness before modeling.",
    )
    file = st.file_uploader("Upload a cleaned or merged NHANES CSV", type="csv")
    c_use, c_reset, _ = st.columns([1, 1, 2])
    if file and c_use.button("Use this file", use_container_width=True):
        try:
            st.session_state.data = prepare_upload(file)
            st.rerun()
        except (DataToolkitError, ValueError, KeyError) as error:
            st.error(f"Could not use this file: {error}")
    if c_reset.button("Load default dataset", use_container_width=True):
        st.session_state.pop("data", None)
        st.rerun()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    render_kpi_row(
        [
            ("Records", f"{len(data):,}", "Active cohort rows"),
            ("Missing Values", f"{int(data.isna().sum().sum()):,}", "Cells requiring care"),
            ("Duplicate Rows", f"{int(data.duplicated().sum()):,}", "Exact row collisions"),
        ]
    )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    tab_missing, tab_preview = st.tabs(["Missingness Report", "Data Preview"])
    with tab_missing:
        st.dataframe(data.isna().sum().rename("missing"), use_container_width=True)
    with tab_preview:
        st.dataframe(data.head(10), use_container_width=True)

    with st.expander("Enter records manually (stored for this session only)"):
        render_entry()


def filter_data(data):
    st.sidebar.markdown("### Cohort Filters")
    low, high = int(data["age"].min()), int(data["age"].max())
    ages = st.sidebar.slider("Age range", low, high, (low, high))
    groups = st.sidebar.multiselect("Smoking group", GROUPS, default=GROUPS)
    sex = st.sidebar.selectbox(
        "Sex", ["All", *SEX], format_func=lambda x: SEX.get(x, x)
    )
    race = st.sidebar.selectbox(
        "Race / Ethnicity",
        ["All", *RACE_ETHNICITY],
        format_func=lambda x: RACE_ETHNICITY.get(x, x),
    )
    result = data[
        data["age"].between(*ages) & data["smoking_group"].isin(groups)
    ]
    if sex != "All":
        result = result[result["sex"] == sex]
    if race != "All":
        result = result[result["race_ethnicity"] == race]
    return result


def overview_page(data):
    render_hero(
        "NHANES 2011–2012",
        "BreatheScope",
        "Smoking history and lung-function analytics for educational exploration — not for diagnosis or causal inference.",
    )
    if data.empty:
        st.warning("No participants match the current filters.")
        return

    render_kpi_row(
        [
            ("Participants", f"{len(data):,}", "Filtered cohort size"),
            ("Mean FEV1", f"{data['fev1'].mean():,.0f} mL", "Forced expiratory volume"),
            ("Mean FEV1/FVC", f"{(data['fev1'] / data['fvc']).mean():.3f}", "Tiffeneau-Pinelli index"),
        ]
    )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    with st.expander("Cohort Preview (first 10 records)", expanded=True):
        st.dataframe(data.head(10), use_container_width=True)


def show(fig, ax, title, xlabel, ylabel):
    ax.set_title(title, pad=10, fontweight="semibold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")
    legend = ax.legend(frameon=True, facecolor=PALETTE["indigo_soft"], edgecolor=PALETTE["border"])
    if legend:
        for text in legend.get_texts():
            text.set_color(PALETTE["ivory"])
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def charts_page(data):
    apply_matplotlib_theme()
    render_hero(
        "Exploratory Analysis",
        "Smoking-Group Exploration",
        "Compare spirometry distributions, dispersion, and age trajectories across smoking strata.",
    )
    outliers = st.checkbox("Show outliers on box plot", value=True)
    groups = {name: data[data["smoking_group"] == name] for name in GROUPS}
    groups = {name: rows for name, rows in groups.items() if len(rows)}
    if not groups:
        st.warning("No participants match the current filters.")
        return

    colors = {
        "Never smoker": PALETTE["celadon"],
        "Former smoker": PALETTE["gold"],
        "Current smoker": "#E07A5F",
    }
    left, right = st.columns(2, gap="medium")

    with left:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        for name, rows in groups.items():
            ax.bar(name, len(rows), color=colors[name], label=name)
        show(fig, ax, "Participants by smoking group", "Smoking group", "Participants")

        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        boxes = ax.boxplot(
            [rows["fev1"] for rows in groups.values()],
            showfliers=outliers,
            patch_artist=True,
        )
        for name, box in zip(groups, boxes["boxes"]):
            box.set_facecolor(colors[name])
            box.set_edgecolor("#FFFFFF")
            box.set_alpha(0.85)
            box.set_label(name)
        ax.set_xticks(range(1, len(groups) + 1), list(groups))
        show(fig, ax, "FEV1 by smoking group", "Smoking group", "FEV1 (mL)")

    with right:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        ax.hist(
            [rows["fev1"] for rows in groups.values()],
            bins=30,
            stacked=True,
            label=list(groups),
            color=[colors[name] for name in groups],
        )
        show(fig, ax, "FEV1 distribution", "FEV1 (mL)", "Participants")

        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        for name, rows in groups.items():
            ax.scatter(
                rows["age"],
                rows["fev1"],
                s=14,
                alpha=0.6,
                color=colors[name],
                label=name,
            )
        show(fig, ax, "Age vs FEV1", "Age (years)", "FEV1 (mL)")

    results = LungAnalyzer().analyze(pd.concat(groups.values()))
    t_stats, t_corr, t_out = st.tabs(
        ["Descriptive Statistics", "Correlation Matrix", "Outliers (1.5 × IQR)"]
    )
    with t_stats:
        st.dataframe(results["statistics"].round(1), use_container_width=True)
    with t_corr:
        st.dataframe(results["correlation"].round(2), use_container_width=True)
    with t_out:
        st.dataframe(results["outliers"], use_container_width=True)


def downloads_page(data):
    render_hero(
        "Artifacts",
        "Downloads",
        "Export your filtered NHANES cohort and serialized model evaluation summary.",
    )
    render_kpi_row(
        [
            ("Export Rows", f"{len(data):,}", "Matches active sidebar filters"),
            ("Columns", f"{data.shape[1]}", "Standardized schema"),
            ("Format", "CSV / JSON", "Ready for downstream teams"),
        ]
    )
    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="bs-panel"><strong>Filtered Cohort</strong><br><span style="color:#9AA8B8;font-size:13px;">Cleaned NHANES rows with current filters applied.</span></div>', unsafe_allow_html=True)
        st.download_button(
            "Download filtered cleaned data (CSV)",
            data.to_csv(index=False),
            "breathescope_cleaned_data.csv",
            "text/csv",
            use_container_width=True,
        )
    with c2:
        model = load_model()
        st.markdown('<div class="bs-panel"><strong>Evaluation Summary</strong><br><span style="color:#9AA8B8;font-size:13px;">Model metrics serialized alongside cohort count.</span></div>', unsafe_allow_html=True)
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
                use_container_width=True,
            )
        else:
            st.caption("No trained model artifact available yet.")


def main():
    inject_theme()

    with st.sidebar:
        st.markdown(
            "<div style='font-family:Fraunces,serif;font-size:26px;color:#A9CDBE;'>🫁 BreatheScope</div>"
            "<div style='color:#9AA8B8;font-size:12px;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:10px;'>Spirometry Studio</div>",
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()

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
