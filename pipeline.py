import json
import logging
from pathlib import Path
import joblib

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class BreatheScopePipeline:
    """Member 3: Coordinates DatasetLoader, DataCleaner, LungAnalyzer, and LungFunctionModel."""

    def __init__(self, loader=None, cleaner=None, analyzer=None, model=None, output_dir="outputs"):
        self.loader = loader
        self.cleaner = cleaner
        self.analyzer = analyzer
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.raw_df = None
        self.clean_df = None
        self.transformed_df = None
        self.audit_log = {}
        self.analysis_results = {}
        self.model_results = {}

    def load_data(self, file_paths: dict):
        logger.info("Loading datasets...")
        self.raw_df = self.loader.load_and_merge(file_paths)
        return self.raw_df

    def clean_data(self):
        logger.info("Cleaning data...")
        self.clean_df, self.audit_log = self.cleaner.clean(self.raw_df)
        return self.clean_df, self.audit_log

    def transform_data(self):
        logger.info("Transforming data...")
        self.transformed_df = self.cleaner.transform(self.clean_df)
        return self.transformed_df

    def analyze_data(self):
        logger.info("Analyzing data...")
        self.analysis_results = self.analyzer.analyze(self.transformed_df)
        return self.analysis_results

    def predict_FEV1(self):
        logger.info("Training and evaluating models...")
        self.model_results = self.model.train_and_evaluate(self.transformed_df)
        return self.model_results

    def save_output(self):
        logger.info("Saving outputs to %s", self.output_dir)

        csv_path = self.output_dir / "breathescope_cleaned_data.csv"
        if self.transformed_df is not None:
            self.transformed_df.to_csv(csv_path, index=False)

        model_path = self.output_dir / "fev1_model_pipeline.joblib"
        if "best_pipeline" in self.model_results and self.model_results["best_pipeline"] is not None:
            joblib.dump(self.model_results["best_pipeline"], model_path)

        summary_path = self.output_dir / "breathescope_evaluation_summary.json"
        summary_payload = {
            "row_count": int(len(self.transformed_df)) if self.transformed_df is not None else 0,
            "audit_log": self.audit_log,
            "metrics": self.model_results.get("metrics", {}),
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=4)

        return {
            "cleaned_csv": str(csv_path),
            "model_file": str(model_path),
            "summary_json": str(summary_path),
        }

    def run_all(self, file_paths: dict):
        self.load_data(file_paths)
        self.clean_data()
        self.transform_data()
        self.analyze_data()
        self.predict_FEV1()
        return self.save_output()
