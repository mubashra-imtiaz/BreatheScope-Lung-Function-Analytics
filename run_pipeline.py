"""Run the whole backend: python run_pipeline.py"""
from pathlib import Path

from DataToolkit.backend import (DataCleaner, DatasetLoader, LungAnalyzer,
                                 PipelineModel)
from pipeline import BreatheScopePipeline

ROOT = Path(__file__).parent
files = {name: ROOT / "data" / "raw" / f"{name}.csv"
         for name in ["DEMO_G", "BMX_G", "SMQ_G", "SPX_G"]}

pipeline = BreatheScopePipeline(
    loader=DatasetLoader(), cleaner=DataCleaner(), analyzer=LungAnalyzer(),
    model=PipelineModel(), output_dir=ROOT / "outputs")
print(pipeline.run_all(files))
print(pipeline.audit_log)
