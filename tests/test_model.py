from pathlib import Path

import pandas as pd
import pytest

from DataToolkit.model import LungFunctionModel, ModelError


@pytest.fixture(scope="module")
def trained():
    model = LungFunctionModel()
    data = Path(__file__).resolve().parents[1] / "data" / "processed" / "cleaned_data.csv"
    model.train(pd.read_csv(data))
    return model


def test_both_models_report_metrics(trained):
    assert list(trained.metrics.index) == ["Basic", "Smoking-extended"]
    assert (trained.metrics["RMSE"] >= trained.metrics["MAE"]).all()


def test_target_and_leaky_columns_not_used(trained):
    for numeric, categorical in trained.FEATURES.values():
        assert not {"fev1", "fvc", "participant_id"} & set(numeric + categorical)


def test_prediction_form(trained):
    result = trained.predict(40, 1, 3, 175, 75, "Former smoker", 18, 30, 10)
    assert all(500 < value < 7000 for value in result.values())


def test_predicts_users_own_rows(trained):
    row = {"age": 40, "sex": 1, "race_ethnicity": 3, "height_cm": 175,
           "weight_kg": 75, "smoking_group": "Never smoker"}
    result = trained.predict_many(pd.DataFrame([row, {**row, "age": 5}]))
    assert result["predicted_fev1_Basic"].notna().tolist() == [True, False]


def test_bad_input_rejected(trained):
    with pytest.raises(ModelError):
        trained.predict(10, 1, 3, 140, 35)
