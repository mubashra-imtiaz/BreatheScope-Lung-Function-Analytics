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

st.set_page_config(page_title="BreatheScope", page_icon="🫁", layout="wide")

# BreatheScope visual identity: Indigo, Celadon, and Gold.
BREATHESCOPE_CSS = """
<style>
:root {
    --bs-indigo: #101629;
    --bs-indigo-soft: #19233B;
    --bs-celadon: #B8DCCB;
    --bs-celadon-deep: #8FBDA8;
    --bs-gold: #F0C34E;
    --bs-ink: #182235;
    --bs-paper: #F4F3EC;
}
.stApp {
    background:
        radial-gradient(circle at 88% 3%, rgba(240,195,78,.09), transparent 24rem),
        linear-gradient(145deg, #101629 0%, #151E33 58%, #101629 100%);
    color: #F4F3EC;
}
[data-testid="stHeader"] {
    background: rgba(16,22,41,.88);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101629 0%, #19233B 100%);
    border-right: 1px solid rgba(184,220,203,.18);
}
[data-testid="stSidebar"] * {
    color: #EAF2EC;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label {
    color: #EAF2EC !important;
}
input[type="checkbox"], input[type="radio"] {
    accent-color: #F0C34E !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2 {
    color: var(--bs-celadon) !important;
    letter-spacing: .02em;
}
h1, h2, h3 {
    color: var(--bs-celadon) !important;
    letter-spacing: -.025em;
}
h1 { font-weight: 750 !important; }
p, label, [data-testid="stMarkdownContainer"] {
    color: #E8EDE8;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #B8DCCB 0%, #D1E8DC 100%);
    border: 1px solid rgba(240,195,78,.55);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 10px 28px rgba(0,0,0,.16);
}
[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: #26384A !important;
    font-weight: 700;
}
[data-testid="stMetric"] * {
    color: #101629 !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] *,
[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
    color: #101629 !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #101629 !important;
    font-weight: 800;
}
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #F4F3EC;
    border: 1px solid rgba(184,220,203,.45);
    border-radius: 12px;
    overflow: hidden;
}
.stButton > button, .stDownloadButton > button {
    background: var(--bs-gold);
    color: var(--bs-indigo) !important;
    border: 1px solid var(--bs-gold);
    border-radius: 10px;
    font-weight: 750;
    transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #FFDA78;
    border-color: #FFDA78;
    color: var(--bs-indigo) !important;
    transform: translateY(-1px);
}
.stTextInput input, .stNumberInput input, .stTextArea textarea,
.stSelectbox [data-baseweb="select"],
.stMultiSelect [data-baseweb="select"],
.stDateInput input {
    background: #F4F3EC !important;
    color: #182235 !important;
    border-radius: 9px !important;
}

/* Sidebar dropdowns: dark text on light Celadon-paper controls. */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #F4F3EC !important;
    border: 1px solid #B8DCCB !important;
    border-radius: 9px !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div {
    color: #182235 !important;
    -webkit-text-fill-color: #182235 !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #182235 !important;
    color: #182235 !important;
}
div[data-baseweb="popover"],
div[data-baseweb="popover"] [role="listbox"],
div[data-baseweb="popover"] [role="option"],
div[data-baseweb="menu"],
div[data-baseweb="menu"] * {
    background-color: #F4F3EC !important;
    color: #182235 !important;
    -webkit-text-fill-color: #182235 !important;
}
div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] [aria-selected="true"] {
    background-color: #B8DCCB !important;
    color: #101629 !important;
}

.stSlider [data-testid="stThumbValue"] {
    color: var(--bs-gold);
}
.stProgress > div > div {
    background-color: var(--bs-gold);
}
hr {
    border-color: rgba(184,220,203,.22);
}
[data-testid="stAlert"] {
    border-radius: 12px;
    background: #EAF1FA !important;
}
[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: #182235 !important;
}
[data-testid="stExpander"] {
    background: rgba(184,220,203,.07);
    border: 1px solid rgba(184,220,203,.22);
    border-radius: 12px;
}
[data-testid="stFileUploader"] {
    background: rgba(184,220,203,.07);
    border: 1px dashed rgba(184,220,203,.55);
    border-radius: 14px;
    padding: 12px;
}
footer { visibility: hidden; }
</style>
"""

st.markdown(BREATHESCOPE_CSS, unsafe_allow_html=True)

# Keep Matplotlib charts visually consistent with the application palette.
plt.rcParams.update({
    "figure.facecolor": "#F4F3EC",
    "axes.facecolor": "#F4F3EC",
    "axes.edgecolor": "#101629",
    "axes.labelcolor": "#182235",
    "text.color": "#182235",
    "xtick.color": "#182235",
    "ytick.color": "#182235",
    "axes.titleweight": "bold",
    "axes.titlecolor": "#101629",
    "grid.color": "#B8DCCB",
    "grid.alpha": 0.55,
})

SEX = {1: "Male", 2: "Female"}
GROUPS = ["Never smoker", "Former smoker", "Current smoker"]
REQUIRED = ["age", "sex", "race_ethnicity", "smoking_group", "fev1", "fvc"]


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
    st.title("Data Upload and Quality")
    file = st.file_uploader("Upload a cleaned or merged NHANES CSV", type="csv")
    if file and st.button("Use this file"):
        try:
            st.session_state.data = prepare_upload(file)
            st.rerun()
        except (DataToolkitError, ValueError, KeyError) as error:
            st.error(f"Could not use this file: {error}")
    if st.button("Load the default dataset"):
        st.session_state.pop("data", None)
        st.rerun()

    for column, (label, value) in zip(st.columns(3), [
            ("Records", len(data)),
            ("Missing values", int(data.isna().sum().sum())),
            ("Duplicate rows", int(data.duplicated().sum()))]):
        column.metric(label, f"{value:,}")
    st.subheader("Missing values by column")
    st.dataframe(data.isna().sum().rename("missing"))
    st.subheader("Preview")
    st.dataframe(data.head(10))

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
    st.title("BreatheScope: Smoking History and Lung-Function Analytics")
    st.info("Educational exploration of NHANES 2011-2012. "
            "Not for diagnosis or causal conclusions.")
    if data.empty:
        st.warning("No participants match the filters.")
        return
    first, second, third = st.columns(3)
    first.metric("Participants", f"{len(data):,}")
    second.metric("Mean FEV1", f"{data['fev1'].mean():,.0f} mL")
    third.metric("Mean FEV1/FVC", f"{(data['fev1'] / data['fvc']).mean():.3f}")
    st.dataframe(data.head(10))


def show(fig, ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def charts_page(data):
    st.title("Smoking-Group Exploration")
    outliers = st.checkbox("Show outliers on box plot", value=True)
    groups = {name: data[data["smoking_group"] == name] for name in GROUPS}
    groups = {name: rows for name, rows in groups.items() if len(rows)}
    if not groups:
        st.warning("No participants match the filters.")
        return
    colors = dict(zip(GROUPS, ["#101629", "#8FBDA8", "#F0C34E"]))
    left, right = st.columns(2)

    with left:
        fig, ax = plt.subplots()
        for name, rows in groups.items():
            ax.bar(name, len(rows), color=colors[name], label=name)
        show(fig, ax, "Participants by smoking group",
             "Smoking group", "Participants")

        fig, ax = plt.subplots()
        boxes = ax.boxplot([rows["fev1"] for rows in groups.values()],
                           showfliers=outliers, patch_artist=True)
        for name, box in zip(groups, boxes["boxes"]):
            box.set_facecolor(colors[name])
            box.set_label(name)
        ax.set_xticks(range(1, len(groups) + 1), list(groups))
        show(fig, ax, "FEV1 by smoking group", "Smoking group", "FEV1 (mL)")

    with right:
        fig, ax = plt.subplots()
        ax.hist([rows["fev1"] for rows in groups.values()], bins=30,
                stacked=True, label=list(groups),
                color=[colors[name] for name in groups])
        show(fig, ax, "FEV1 distribution", "FEV1 (mL)", "Participants")

        fig, ax = plt.subplots()
        for name, rows in groups.items():
            ax.scatter(rows["age"], rows["fev1"], s=10, alpha=0.5,
                       color=colors[name], label=name)
        show(fig, ax, "Age vs FEV1", "Age (years)", "FEV1 (mL)")

    results = LungAnalyzer().analyze(pd.concat(groups.values()))
    st.subheader("Descriptive statistics")
    st.dataframe(results["statistics"].round(1))
    st.subheader("Correlation")
    st.dataframe(results["correlation"].round(2))
    st.subheader("Outliers (1.5 x IQR rule)")
    st.dataframe(results["outliers"])


def downloads_page(data):
    st.title("Downloads")
    st.download_button("Download filtered cleaned data (CSV)",
                       data.to_csv(index=False),
                       "breathescope_cleaned_data.csv", "text/csv")
    model = load_model()
    if model is not None:
        summary = {"filtered_records": len(data),
                   "model_metrics": model.metrics.to_dict(orient="index")}
        st.download_button("Download evaluation summary (JSON)",
                           json.dumps(summary, indent=4),
                           "breathescope_summary.json", "application/json")


def main():
    st.sidebar.title("🫁 BreatheScope")
    page = st.sidebar.radio("Page", [
        "Overview", "Data Upload and Quality", "Smoking-Group Exploration",
        "Model Results", "Prediction", "Downloads"])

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
