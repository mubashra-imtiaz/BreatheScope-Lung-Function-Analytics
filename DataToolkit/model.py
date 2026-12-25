"""LungFunctionModel: Basic vs Smoking-extended FEV1 regression."""
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from DataToolkit.exceptions import DataToolkitError

logger = logging.getLogger("BreatheScope")

TARGET = "fev1"
BASIC_NUMERIC = ["age", "height_cm", "weight_kg"]
BASIC_CATEGORICAL = ["sex", "race_ethnicity"]
SMOKING_NUMERIC = ["age_started_smoking", "years_smoked",
                   "cigarettes_per_day_when_quit", "years_since_quit"]
SMOKING_CATEGORICAL = ["smoking_group"]
SMOKING_GROUPS = ["Never smoker", "Former smoker", "Current smoker", "Unknown"]

# NHANES RIDRETH3 codes, for the prediction form's dropdown
RACE_ETHNICITY = {1: "Mexican American", 2: "Other Hispanic",
                  3: "Non-Hispanic White", 4: "Non-Hispanic Black",
                  6: "Non-Hispanic Asian", 7: "Other / Multiracial"}

# NHANES SMQ050U codes: 1 = days, 2 = weeks, 3 = months, 4 = years
UNITS_PER_YEAR = {1: 365.25, 2: 52.18, 3: 12, 4: 1}


class ModelError(DataToolkitError):
    pass


def add_smoking_features(data):
    """Turn raw questionnaire answers (with skips) into model features."""
    df = data.copy()
    never = df["smoking_group"] == "Never smoker"
    former = df["smoking_group"] == "Former smoker"
    current = df["smoking_group"] == "Current smoker"

    # 0 means "never smoked regularly", so it is not a real starting age
    start = df["age_started_smoking"].where(df["age_started_smoking"] > 0)
    no_regular = df["age_started_smoking"] == 0
    df["age_started_smoking"] = start

    divisor = df["quit_smoking_unit"].map(UNITS_PER_YEAR)
    df["years_since_quit"] = df["quit_smoking_duration"] / divisor
    quit_age = df["age_last_smoked_regularly"].fillna(
        df["age"] - df["years_since_quit"])

    years = pd.Series(np.nan, index=df.index)
    years[never | no_regular] = 0
    years[current & ~no_regular] = df["age"] - start
    years[former & ~no_regular] = quit_age - start
    df["years_smoked"] = years.clip(lower=0)

    # NHANES columns here record cigarettes per day for former smokers only
    df.loc[never, "cigarettes_per_day_when_quit"] = 0
    return df


class LungFunctionModel:
    """Trains both experiments on identical participants and compares them."""

    FEATURES = {
        "Basic": (BASIC_NUMERIC, BASIC_CATEGORICAL),
        "Smoking-extended": (BASIC_NUMERIC + SMOKING_NUMERIC,
                             BASIC_CATEGORICAL + SMOKING_CATEGORICAL),
    }

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.models = {}
        self.metrics = None
        self.test_predictions = None

    def _build_pipeline(self, numeric, categorical):
        numeric_steps = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
        categorical_steps = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ])
        prepare = ColumnTransformer([
            ("numeric", numeric_steps, numeric),
            ("categorical", categorical_steps, categorical),
        ])
        forest = RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5,
            random_state=self.random_state, n_jobs=-1)
        return Pipeline([("prepare", prepare), ("model", forest)])

    def train(self, cleaned_data):
        """Fit both models. Returns a table of CV and test metrics."""
        needed = ["age", "sex", "race_ethnicity", "height_cm", "weight_kg", "smoking_group",
                  "age_started_smoking", "age_last_smoked_regularly",
                  "cigarettes_per_day_when_quit", "quit_smoking_duration",
                  "quit_smoking_unit", TARGET]
        missing = [c for c in needed if c not in cleaned_data.columns]
        if missing:
            raise ModelError(f"Missing columns: {missing}")
        if len(cleaned_data) < 1000:
            raise ModelError("At least 1,000 records are required.")

        data = add_smoking_features(cleaned_data.dropna(subset=[TARGET]))
        # One split shared by both experiments
        train, test = train_test_split(
            data, test_size=self.test_size, random_state=self.random_state)
        folds = KFold(n_splits=5, shuffle=True, random_state=self.random_state)

        rows = []
        self.test_predictions = test[["age", "smoking_group", TARGET]].copy()
        for name, (numeric, categorical) in self.FEATURES.items():
            columns = numeric + categorical
            pipeline = self._build_pipeline(numeric, categorical)
            cv_rmse = -cross_val_score(
                pipeline, train[columns], train[TARGET], cv=folds,
                scoring="neg_root_mean_squared_error")
            pipeline.fit(train[columns], train[TARGET])
            predicted = pipeline.predict(test[columns])
            self.models[name] = pipeline
            self.test_predictions[name] = predicted
            rows.append({
                "experiment": name,
                "CV_RMSE": cv_rmse.mean(),
                "CV_RMSE_std": cv_rmse.std(),
                "MAE": mean_absolute_error(test[TARGET], predicted),
                "RMSE": np.sqrt(mean_squared_error(test[TARGET], predicted)),
                "R2": r2_score(test[TARGET], predicted),
            })
            logger.info(f"{name} model trained on {len(train)} records.")
        self.metrics = pd.DataFrame(rows).set_index("experiment")
        return self.metrics

    def predict(self, age, sex, race_ethnicity, height_cm, weight_kg,
                smoking_group="Never smoker", age_started=None,
                age_quit=None, cigarettes_per_day=None):
        """Predict FEV1 (mL) with both models, for the Streamlit form.

        sex: 1 = male, 2 = female. race_ethnicity: a RACE_ETHNICITY code.
        age_quit and cigarettes_per_day
        are used for former smokers only.
        """
        if not self.models:
            raise ModelError("Train or load the model first.")
        if not 20 <= age <= 79:
            raise ModelError("Age must be between 20 and 79.")
        if sex not in (1, 2):
            raise ModelError("Sex must be 1 (male) or 2 (female).")
        if race_ethnicity not in RACE_ETHNICITY:
            raise ModelError("Unknown race/ethnicity code.")
        if height_cm <= 0 or weight_kg <= 0:
            raise ModelError("Height and weight must be positive.")
        if smoking_group not in SMOKING_GROUPS[:3]:
            raise ModelError(f"Smoking group must be one of {SMOKING_GROUPS[:3]}.")
        former = smoking_group == "Former smoker"
        smoker = smoking_group != "Never smoker"
        if smoker and age_started is not None and age_started > age:
            raise ModelError("Starting age cannot exceed current age.")
        if former and age_quit is not None:
            if age_quit > age or (age_started and age_quit < age_started):
                raise ModelError("Quit age must be between start age and age.")

        person = pd.DataFrame([{
            "age": age, "sex": sex, "race_ethnicity": race_ethnicity,
            "height_cm": height_cm, "weight_kg": weight_kg,
            "smoking_group": smoking_group,
            "age_started_smoking": age_started if smoker else np.nan,
            "age_last_smoked_regularly": age_quit if former else np.nan,
            "cigarettes_per_day_when_quit": cigarettes_per_day if former else np.nan,
            "quit_smoking_duration": (
                age - age_quit if former and age_quit is not None else np.nan),
            "quit_smoking_unit": 4 if former else np.nan,
        }], dtype=object)
        numbers = [c for c in person.columns if c != "smoking_group"]
        person[numbers] = person[numbers].astype(float)
        person = add_smoking_features(person)

        return {name: float(model.predict(
                    person[sum(self.FEATURES[name], [])])[0])
                for name, model in self.models.items()}

    def predict_many(self, people):
        """Predict FEV1 for every valid row of a user's own table.

        Returns the table with two prediction columns. Invalid rows are
        kept but left without a prediction.
        """
        if not self.models:
            raise ModelError("Train or load the model first.")
        needed = BASIC_NUMERIC + BASIC_CATEGORICAL + ["smoking_group"]
        missing = [c for c in needed if c not in people.columns]
        if missing:
            raise ModelError(f"Missing columns: {missing}")
        if people.empty:
            raise ModelError("The file has no records.")

        data = people.reset_index(drop=True).copy()
        optional = ["age_started_smoking", "age_last_smoked_regularly",
                    "cigarettes_per_day_when_quit",
                    "quit_smoking_duration", "quit_smoking_unit"]
        for column in optional:
            if column not in data.columns:
                data[column] = np.nan
        for column in BASIC_NUMERIC + ["sex", "race_ethnicity"] + optional:
            data[column] = pd.to_numeric(data[column], errors="coerce")

        valid = (data["age"].between(20, 79)
                 & data["sex"].isin([1, 2])
                 & data["race_ethnicity"].isin(list(RACE_ETHNICITY))
                 & data["smoking_group"].isin(SMOKING_GROUPS[:3])
                 & (data["height_cm"].isna() | data["height_cm"].between(135, 205))
                 & (data["weight_kg"].isna() | data["weight_kg"].between(40, 220)))
        if not valid.any():
            raise ModelError("No valid rows. Check the codes and ranges.")

        features = add_smoking_features(data[valid])
        result = people.reset_index(drop=True).copy()
        for name, model in self.models.items():
            column = f"predicted_fev1_{name}"
            result[column] = np.nan
            result.loc[valid, column] = model.predict(
                features[sum(self.FEATURES[name], [])]).round()
        return result

    def save(self, path):
        if not self.models:
            raise ModelError("Nothing to save: train the model first.")
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
