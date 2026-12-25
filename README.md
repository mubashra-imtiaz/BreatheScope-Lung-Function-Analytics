# BreatheScope
Predicts baseline FEV1 with and without smoking history.
Educational use only, not for diagnosis or causal conclusions.

## Data
NHANES 2011-2012 (CDC/NCHS): DEMO_G, BMX_G, SMQ_G, SPX_G.
6,223 merged records, 3,721 after cleaning.

## Run (from this folder)
    pip install -r requirements.txt
    python run_pipeline.py
    streamlit run app.py
    python -m pytest tests

## Results (same 745 test participants)
| Model | MAE (mL) | RMSE (mL) | R2 |
|---|---|---|---|
| Basic | 378 | 487 | 0.701 |
| Smoking-extended | 371 | 478 | 0.713 |

## AI use
Claude (Anthropic) wrote model.py, backend.py, run_pipeline.py, model_pages.py,
test_model.py and the combined app.py, and helped with troubleshooting.
