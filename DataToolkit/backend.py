"""Classes that connect the group's code to BreatheScopePipeline."""
import pandas as pd

from DataToolkit import data_cleaner, data_loader, data_validator
from DataToolkit.config import COLUMN_MAPPING
from DataToolkit.model import LungFunctionModel

MEASURES = ["age", "height_cm", "weight_kg", "bmi", "fev1", "fvc"]


class DatasetLoader:
    def load_and_merge(self, file_paths):
        """file_paths: {"DEMO_G": path, "BMX_G": ..., "SMQ_G": ..., "SPX_G": ...}"""
        tables = []
        for path in file_paths.values():
            table = data_loader.load_file(path)
            # drop saved row numbers, which would clash during the merge
            tables.append(table.loc[:, ~table.columns.str.startswith("Unnamed")])
        return data_loader.merge_data(tables)


class DataCleaner:
    def clean(self, raw):
        data_validator.validate_columns(raw, list(COLUMN_MAPPING))
        cleaned = data_cleaner.clean_dataset(raw[list(COLUMN_MAPPING)])
        audit = {"merged_rows": len(raw), "rows_after_cleaning": len(cleaned),
                 "rows_excluded": len(raw) - len(cleaned)}
        return cleaned, audit

    def transform(self, cleaned):
        # Encoding, imputation and scaling happen inside the model pipeline,
        # so they are learned from training data only.
        return cleaned.assign(fev1_fvc_ratio=cleaned["fev1"] / cleaned["fvc"])


class LungAnalyzer:
    """Descriptive statistics, correlation and outlier detection."""

    def describe(self, data):
        return data[MEASURES].describe().T

    def correlation(self, data):
        return data[MEASURES].corr()

    def outliers(self, data):
        """Count values outside 1.5 x IQR. They are flagged, not removed."""
        low, high = data[MEASURES].quantile(0.25), data[MEASURES].quantile(0.75)
        spread = 1.5 * (high - low)
        outside = data[MEASURES].lt(low - spread) | data[MEASURES].gt(high + spread)
        return outside.sum().rename("outliers")

    def analyze(self, data):
        return {"statistics": self.describe(data),
                "correlation": self.correlation(data),
                "outliers": self.outliers(data)}


class PipelineModel(LungFunctionModel):
    """Inherits LungFunctionModel and adds the method the pipeline calls."""

    def train_and_evaluate(self, data):
        metrics = self.train(data)
        best = metrics["CV_RMSE"].idxmin()  # chosen without using test scores
        return {"metrics": metrics.to_dict(orient="index"),
                "best_pipeline": self.models[best]}
