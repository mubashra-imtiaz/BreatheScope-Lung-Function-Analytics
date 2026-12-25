"""Member 2 frontend: Model Results and Prediction pages."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from DataToolkit.model import RACE_ETHNICITY, LungFunctionModel, ModelError

DATA_PATH = Path(__file__).parent / "data" / "processed" / "cleaned_data.csv"


@st.cache_resource(show_spinner="Training models (about a minute)...")
def get_model():
    model = LungFunctionModel()
    model.train(pd.read_csv(DATA_PATH))
    return model


def load_model():
    """Return the trained model, or show why it could not be trained."""
    try:
        return get_model()
    except (FileNotFoundError, ModelError) as error:
        st.error(f"Could not train the models: {error}")
        return None


def render_model_results():
    st.title("Model Results")
    st.caption("Random Forest, NHANES 2011-2012. "
               "Both models use the same training and test participants.")
    model = load_model()
    if model is None:
        return

    metrics = model.metrics
    for name, column in zip(metrics.index, st.columns(2)):
        with column:
            st.subheader(name)
            st.metric("MAE", f"{metrics.loc[name, 'MAE']:.0f} mL")
            st.metric("RMSE", f"{metrics.loc[name, 'RMSE']:.0f} mL")
            st.metric("R²", f"{metrics.loc[name, 'R2']:.3f}")
    st.dataframe(metrics.round(3))

    measure = st.selectbox("Compare models by", ["MAE", "RMSE", "R2"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, color in zip(metrics.index, ["tab:blue", "tab:orange"]):
        ax.bar(name, metrics.loc[name, measure], color=color, label=name)
    ax.set_title(f"{measure} by model")
    ax.set_xlabel("Model")
    ax.set_ylabel("R²" if measure == "R2" else f"{measure} (mL)")
    ax.set_ylim(0, metrics[measure].max() * 1.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    choice = st.selectbox("Actual vs predicted for", list(metrics.index))
    test = model.test_predictions
    fig, ax = plt.subplots(figsize=(7, 5))
    for group, rows in test.groupby("smoking_group"):
        ax.scatter(rows["fev1"], rows[choice], s=12, alpha=0.6, label=group)
    limits = [test["fev1"].min(), test["fev1"].max()]
    ax.plot(limits, limits, "k--", label="Perfect prediction")
    ax.set_title(f"Actual vs predicted FEV1 ({choice})")
    ax.set_xlabel("Actual FEV1 (mL)")
    ax.set_ylabel("Predicted FEV1 (mL)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.download_button("Download metrics (CSV)", metrics.to_csv(),
                       "model_metrics.csv", "text/csv")


def render_prediction_form():
    st.title("FEV1 Prediction")
    st.warning("For education only. This is not a diagnosis.")
    model = load_model()
    if model is None:
        return

    one, many = st.tabs(["One person", "Upload a CSV"])
    with one:
        person_form(model)
    with many:
        file_form(model)


def file_form(model):
    """Predict for the user's own file; NHANES is only used for training."""
    template = pd.DataFrame([{
        "age": 40, "sex": 1, "race_ethnicity": 3, "height_cm": 175,
        "weight_kg": 75, "smoking_group": "Former smoker",
        "age_started_smoking": 18, "age_last_smoked_regularly": 30,
        "cigarettes_per_day_when_quit": 10}])
    st.download_button("Download CSV template", template.to_csv(index=False),
                       "template.csv", "text/csv")
    st.caption("sex: 1 male, 2 female. race_ethnicity: "
               + ", ".join(f"{k} {v}" for k, v in RACE_ETHNICITY.items())
               + ". smoking_group: Never smoker, Former smoker or "
                 "Current smoker.")
    file = st.file_uploader("Upload your CSV", type="csv", key="predict_file")
    if file is None:
        return
    try:
        result = model.predict_many(pd.read_csv(file))
    except (ModelError, ValueError) as error:
        st.error(str(error))
        return
    skipped = int(result["predicted_fev1_Basic"].isna().sum())
    st.success(f"Predicted {len(result) - skipped} of {len(result)} rows.")
    if skipped:
        st.warning(f"{skipped} rows had invalid values and were skipped.")
    st.dataframe(result)
    st.download_button("Download predictions (CSV)",
                       result.to_csv(index=False),
                       "predictions.csv", "text/csv")


def person_form(model):
    left, right = st.columns(2)
    age = left.number_input("Age (years)", 20, 79, 40)
    sex = left.selectbox("Sex", [1, 2],
                         format_func={1: "Male", 2: "Female"}.get)
    race = left.selectbox("Race / Ethnicity", list(RACE_ETHNICITY),
                          format_func=RACE_ETHNICITY.get)
    height = right.number_input("Height (cm)", 135.0, 205.0, 170.0)
    weight = right.number_input("Weight (kg)", 40.0, 220.0, 70.0)
    group = right.selectbox(
        "Smoking history",
        ["Never smoker", "Former smoker", "Current smoker"])

    started = quit_age = cigarettes = None
    if group != "Never smoker":
        started = st.number_input("Age started smoking", 5, int(age), 18)
    if group == "Former smoker":
        quit_age = st.number_input("Age quit smoking", int(started),
                                   int(age), int(age))
        cigarettes = st.number_input("Cigarettes per day before quitting",
                                     1, 95, 10)

    if st.button("Predict FEV1", type="primary"):
        try:
            result = model.predict(age, sex, race, height, weight, group,
                                   started, quit_age, cigarettes)
        except ModelError as error:
            st.error(str(error))
            return
        for name, column in zip(result, st.columns(2)):
            column.metric(f"{name} model", f"{result[name]:,.0f} mL")
            column.caption("Typical test error (RMSE): "
                           f"{model.metrics.loc[name, 'RMSE']:.0f} mL")
