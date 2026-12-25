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
from story import render_hero, render_story
from style import GROUP_COLORS, apply_style

st.set_page_config(page_title="BreatheScope", page_icon="🫁", layout="wide")
apply_style()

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
    render_hero(data)
    st.info("Educational exploration of NHANES 2011-2012. "
            "Not for diagnosis or causal conclusions.")
    if data.empty:
        st.warning("No participants match the filters.")
        return
    first, second, third = st.columns(3)
    first.metric("Participants", f"{len(data):,}")
    second.metric("Mean FEV1", f"{data['fev1'].mean():,.0f} mL")
    third.metric("Mean FEV1/FVC", f"{(data['fev1'] / data['fvc']).mean():.3f}")
    render_story(data)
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
    colors = dict(zip(GROUPS, GROUP_COLORS))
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
