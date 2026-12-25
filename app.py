"""BreatheScope: Smoking History and Lung-Function Analytics.

Run: streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.theme import (
    PALETTE,
    SMOKING_COLORS,
    hero_banner,
    inject_theme,
    kpi_card,
    status_chip,
    stone_header,
)

# --- Existing backend imports (do NOT rewrite backend) ---
try:
    from datatoolkit import (
        DataToolkitError,
        clean_nhanes,
        get_logger,
        missing_report,
        read_data,
    )
    from core.loader import DatasetLoader

    BACKEND_AVAILABLE = True
except Exception as _imp_err:  # pragma: no cover - graceful fallback message
    BACKEND_AVAILABLE = False
    DataToolkitError = Exception  # type: ignore[assignment,misc]
    _BACKEND_IMPORT_ERROR = _imp_err

    def get_logger(name: str = "BreatheScope"):
        import logging

        return logging.getLogger(name)


logger = get_logger("BreatheScope")

st.set_page_config(
    page_title="BreatheScope · Lung-Function Analytics",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "nhanes_2011_2012_clean.csv"
REQUIRED_SCHEMA = ["age", "sex", "height", "weight", "smoking_status", "SPXNFEV1"]
SMOKING_ORDER = ["Never smoker", "Former smoker", "Current smoker"]
PAGES = [
    "Overview",
    "Data Upload and Quality",
    "Smoking-Group Exploration",
    "Model Results",
    "Prediction",
    "Downloads",
]


# ---------------------------------------------------------------------------
# Thin adapters (verify method names against your datatoolkit / core modules)
# ---------------------------------------------------------------------------
def load_dataset_adapter(source: Path | Any) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load and clean NHANES data using DatasetLoader / read_data / clean_nhanes.

    TODO: Confirm exact return signatures of DatasetLoader and clean_nhanes
    in your repository if they return a dict or tuple with different keys.
    """
    if not BACKEND_AVAILABLE:
        raise DataToolkitError(f"Backend import failed: {_BACKEND_IMPORT_ERROR}")

    loader = DatasetLoader()
    raw = loader.load(source) if hasattr(loader, "load") else read_data(source)
    if isinstance(raw, tuple):
        raw_df = raw[0]
    else:
        raw_df = raw

    audit: list[dict[str, Any]] = []
    if "SEQN" in raw_df.columns or not set(REQUIRED_SCHEMA).issubset(raw_df.columns):
        cleaned = clean_nhanes(raw_df)
        if isinstance(cleaned, tuple) and len(cleaned) == 2:
            df, audit = cleaned
        else:
            df = cleaned
            audit = [
                {
                    "step": "Raw → Cleaned",
                    "rows_before": len(raw_df),
                    "rows_after": len(df),
                    "removed": len(raw_df) - len(df),
                }
            ]
    else:
        df = raw_df.copy()
        audit = [
            {
                "step": "Pre-cleaned input",
                "rows_before": len(df),
                "rows_after": len(df),
                "removed": 0,
            }
        ]

    return df, audit


def compute_missing_report_adapter(df: pd.DataFrame) -> pd.DataFrame:
    """TODO: Adjust if missing_report(df) already returns a styled DataFrame."""
    if BACKEND_AVAILABLE:
        rep = missing_report(df)
        if isinstance(rep, pd.Series):
            return rep.rename("missing_count").to_frame().assign(
                missing_pct=lambda d: (d["missing_count"] / max(len(df), 1) * 100).round(2)
            )
        return rep
    counts = df.isna().sum()
    return pd.DataFrame(
        {
            "missing_count": counts,
            "missing_pct": (counts / max(len(df), 1) * 100).round(2),
        }
    )


def get_model_results_adapter(df: pd.DataFrame) -> dict[str, Any]:
    """Run or fetch Basic vs Smoking-extended RandomForestRegressor results.

    TODO: Replace with your BreatheScopePipeline / LungFunctionModel runner call
    once its exact method signature is confirmed.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import KFold, cross_val_score, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    work = df.dropna(subset=["age", "sex", "height", "weight", "smoking_status", "SPXNFEV1"]).copy()
    y = work["SPXNFEV1"].astype(float)

    idx_train, idx_test = train_test_split(work.index, test_size=0.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    def _fit_eval(num_cols: list[str], cat_cols: list[str]) -> dict[str, Any]:
        pre = ColumnTransformer(
            [
                ("num", "passthrough", num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )
        pipe = Pipeline(
            [
                ("prep", pre),
                ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        )
        X_train = work.loc[idx_train, num_cols + cat_cols]
        X_test = work.loc[idx_test, num_cols + cat_cols]
        y_train, y_test = y.loc[idx_train], y.loc[idx_test]

        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        feat_names = list(num_cols)
        if cat_cols:
            ohe = pipe.named_steps["prep"].named_transformers_["cat"]
            feat_names += list(ohe.get_feature_names_out(cat_cols))

        return {
            "pipeline": pipe,
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2": float(r2_score(y_test, pred)),
            "cv_mean": float(cv_r2.mean()),
            "cv_std": float(cv_r2.std()),
            "y_test": y_test.to_numpy(),
            "y_pred": pred,
            "importances": pd.Series(
                pipe.named_steps["model"].feature_importances_, index=feat_names
            ).sort_values(ascending=True),
        }

    basic = _fit_eval(["age", "height", "weight"], ["sex"])
    extended = _fit_eval(["age", "height", "weight"], ["sex", "smoking_status"])
    return {"basic": basic, "extended": extended, "n_train": len(idx_train), "n_test": len(idx_test)}


def count_iqr_outliers(series: pd.Series) -> pd.Series:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)


def apply_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    f = st.session_state.get("filters", {})
    out = df.copy()
    if "age" in out.columns and "age_range" in f:
        lo, hi = f["age_range"]
        out = out[out["age"].between(lo, hi)]
    if "sex" in out.columns and f.get("sex"):
        out = out[out["sex"].isin(f["sex"])]
    if "smoking_status" in out.columns and f.get("smoking"):
        out = out[out["smoking_status"].isin(f["smoking"])]
    if f.get("exclude_outliers") and "SPXNFEV1" in out.columns and len(out) > 4:
        out = out[~count_iqr_outliers(out["SPXNFEV1"])]
    return out


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(df: pd.DataFrame | None) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 6px 2px 14px 2px; border-bottom: 1px solid rgba(169,205,190,0.18); margin-bottom: 14px;">
                <div style="font-family:'Space Grotesk',sans-serif; font-size:24px; font-weight:700; color:#F4F1EA; letter-spacing:-0.02em;">
                    🫁 BreatheScope
                </div>
                <div style="font-size:11px; color:#A9CDBE; letter-spacing:0.10em; text-transform:uppercase; margin-top:2px;">
                    Lung-Function Analytics
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio("Navigation", PAGES, label_visibility="collapsed")

        st.markdown("<hr style='border-color:rgba(169,205,190,0.18); margin:14px 0;'>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:11px; font-weight:600; color:#A9CDBE; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:8px;'>Global Filters</div>",
            unsafe_allow_html=True,
        )

        if df is not None and not df.empty:
            age_min = int(max(20, np.floor(df["age"].min()))) if "age" in df.columns else 20
            age_max = int(min(79, np.ceil(df["age"].max()))) if "age" in df.columns else 79
            age_range = st.slider("Age range", 20, 79, (age_min, age_max), key="f_age")

            sex_opts = sorted(df["sex"].dropna().unique().tolist()) if "sex" in df.columns else []
            sex_sel = st.multiselect("Sex", sex_opts, default=sex_opts, key="f_sex")

            smk_opts = [s for s in SMOKING_ORDER if s in df["smoking_status"].unique()] if "smoking_status" in df.columns else []
            if not smk_opts and "smoking_status" in df.columns:
                smk_opts = sorted(df["smoking_status"].dropna().unique().tolist())
            smk_sel = st.multiselect("Smoking group", smk_opts, default=smk_opts, key="f_smoking")

            excl_out = st.checkbox("Exclude FEV1 outliers (1.5× IQR)", value=False, key="f_outliers")

            st.session_state["filters"] = {
                "age_range": age_range,
                "sex": sex_sel,
                "smoking": smk_sel,
                "exclude_outliers": excl_out,
            }

        st.markdown("<hr style='border-color:rgba(169,205,190,0.18); margin:16px 0 10px 0;'>", unsafe_allow_html=True)
        src = st.session_state.get("data_source", "Default")
        n_rows = len(df) if df is not None else 0
        st.markdown(status_chip(f"Rows: {n_rows:,} · {src}", "ok" if n_rows > 0 else "err"), unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:11px; color:#94A3B8; line-height:1.45; margin-top:10px;'>"
            "Educational use only · NHANES 2011–2012. Not a diagnostic tool; makes no causal claims."
            "</div>",
            unsafe_allow_html=True,
        )
    return page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview(df: pd.DataFrame) -> None:
    hero_banner(
        "NHANES 2011–2012 · CDC Spirometry Study",
        "BreatheScope: Smoking History & Lung-Function Analytics",
        "Explore baseline FEV1 (mL) across smoking strata and benchmark Basic vs. Smoking-extended Random Forest models on an identical 80/20 split.",
    )

    best_r2 = st.session_state.get("best_r2")
    best_r2_str = f"{best_r2:.3f}" if isinstance(best_r2, (int, float)) else "Run Model"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Eligible Participants", f"{len(df):,}", "Filtered cohort rows")
    with c2:
        age_span = f"{int(df['age'].min())}–{int(df['age'].max())} yrs" if not df.empty and "age" in df.columns else "—"
        kpi_card("Age Range", age_span, "NHANES adult sample")
    with c3:
        mean_fev1 = f"{df['SPXNFEV1'].mean():,.0f} mL" if not df.empty and "SPXNFEV1" in df.columns else "—"
        kpi_card("Mean Baseline FEV1", mean_fev1, "Target: SPXNFEV1")
    with c4:
        kpi_card("Best Model R²", best_r2_str, "5-fold CV · RandomForest")

    st.markdown("<h3 style='margin-top:24px;'>How it works</h3>", unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    steps = [
        ("01 · Load", "Merge NHANES 2011–2012 modules (DEMO_G, BMX_G, SMQ_G, SPX_G) on SEQN via DatasetLoader."),
        ("02 · Clean", "Apply schema validation, missing-value auditing, and exclusion tracking with clean_nhanes."),
        ("03 · Model", "Compare Basic vs. Smoking-extended RandomForestRegressor pipelines with identical splits."),
    ]
    for col, (title, desc) in zip((s1, s2, s3), steps):
        with col:
            st.markdown(
                f"""
                <div class="bs-glass">
                    <div style="color:#F2B53A; font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:16px; margin-bottom:6px;">{title}</div>
                    <div style="color:#C9D3DF; font-size:13.5px; line-height:1.5;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="bs-disclaimer">
            <strong style="color:#F4F1EA;">Educational Notice:</strong>
            BreatheScope is designed strictly for university-level exploratory analytics on public CDC NHANES 2011–2012 data.
            It is <strong>not</strong> a clinical diagnostic tool and does <strong>not</strong> establish causal relationships between smoking history and lung function.
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_upload(df: pd.DataFrame | None) -> None:
    hero_banner(
        "Ingestion & Audit",
        "Data Upload & Quality",
        "Switch between the default processed cohort or upload a CSV/XPT file for live schema checks, missingness audits, and exclusion tracking.",
    )

    c_left, c_right = st.columns([2, 1])
    with c_left:
        uploaded = st.file_uploader("Upload NHANES CSV or XPT file", type=["csv", "xpt"])
    with c_right:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("Use default dataset", use_container_width=True):
            try:
                loaded_df, audit = load_dataset_adapter(DEFAULT_DATA_PATH)
                st.session_state["raw_df"] = loaded_df
                st.session_state["audit_log"] = audit
                st.session_state["data_source"] = "Default"
                st.session_state["file_name"] = DEFAULT_DATA_PATH.name
                st.rerun()
            except DataToolkitError as err:
                logger.error(f"Default dataset load failed: {err}")
                st.error(f"Could not load default dataset: {err}")

    if uploaded is not None:
        if st.button("Load uploaded file"):
            try:
                loaded_df, audit = load_dataset_adapter(uploaded)
                st.session_state["raw_df"] = loaded_df
                st.session_state["audit_log"] = audit
                st.session_state["data_source"] = "Uploaded"
                st.session_state["file_name"] = uploaded.name
                st.rerun()
            except DataToolkitError as err:
                logger.error(f"Upload failed for {uploaded.name}: {err}")
                st.error(f"DataToolkitError while loading {uploaded.name}: {err}")
            except Exception as err:
                logger.exception("Unexpected upload error")
                st.error(f"Could not process file: {err}")

    if df is None or df.empty:
        st.info("No dataset loaded yet. Load the default dataset or upload a CSV/XPT file above.")
        return

    st.markdown(
        f"<div style='margin: 12px 0 6px 0;'><strong>File:</strong> {st.session_state.get('file_name', '—')} &nbsp;·&nbsp; <strong>Shape:</strong> {df.shape[0]:,} rows × {df.shape[1]} cols</div>",
        unsafe_allow_html=True,
    )

    chips = "".join(
        status_chip(f"✓ {col}" if col in df.columns else f"✕ {col}", "ok" if col in df.columns else "err")
        for col in REQUIRED_SCHEMA
    )
    st.markdown(f"<div class='bs-glass'><div style='font-size:12px; color:#A9CDBE; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:8px;'>Required Schema Checklist</div>{chips}</div>", unsafe_allow_html=True)

    outlier_count = int(count_iqr_outliers(df["SPXNFEV1"]).sum()) if "SPXNFEV1" in df.columns else 0
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Total Missing Cells", f"{int(df.isna().sum().sum()):,}")
    with k2:
        kpi_card("Duplicate Rows", f"{int(df.duplicated().sum()):,}")
    with k3:
        kpi_card("FEV1 Outliers (1.5×IQR)", f"{outlier_count:,}")

    t_miss, t_audit = st.tabs(["Missing-Value Report", "Exclusion Audit"])
    with t_miss:
        stone_header("Missingness by Column", "Counts and percentages returned by missing_report().")
        st.dataframe(compute_missing_report_adapter(df), use_container_width=True)
    with t_audit:
        audit_df = pd.DataFrame(st.session_state.get("audit_log", []))
        stone_header("Cleaning Exclusion Funnel", "Row retention across each step of clean_nhanes().")
        if not audit_df.empty:
            st.dataframe(audit_df, use_container_width=True)
            fig = go.Figure(
                go.Funnel(
                    y=audit_df["step"],
                    x=audit_df["rows_after"],
                    textinfo="value+percent initial",
                    marker=dict(color=[PALETTE["indigo_mid"], PALETTE["celadon_dark"], PALETTE["gold"]][: len(audit_df)]),
                )
            )
            fig.update_layout(title="Participant Retention Funnel")
            st.plotly_chart(fig, use_container_width=True)


def page_exploration(df: pd.DataFrame) -> None:
    hero_banner(
        "Cohort Exploration",
        "Smoking-Group Exploration",
        "Interactive Plotly views comparing baseline FEV1 (mL) across smoking strata. All charts respect your active sidebar filters.",
    )
    if df.empty:
        st.warning("No participants match the current filters.")
        return

    c_opt1, c_opt2 = st.columns(2)
    split_hist = c_opt1.checkbox("Split FEV1 histogram by smoking group", value=True)
    show_trend = c_opt2.checkbox("Show OLS trendline on Age vs. FEV1", value=True)

    left, right = st.columns(2)
    with left:
        stone_header("Participants by Smoking Group", "Sample size differs across strata—keep group counts in mind when comparing spread.")
        counts = df["smoking_status"].value_counts().reindex(SMOKING_ORDER, fill_value=0).reset_index()
        counts.columns = ["smoking_status", "count"]
        fig_bar = px.bar(
            counts,
            x="smoking_status",
            y="count",
            color="smoking_status",
            color_discrete_map=SMOKING_COLORS,
            text_auto=True,
        )
        fig_bar.update_layout(showlegend=False, xaxis_title="", yaxis_title="Participants")
        st.plotly_chart(fig_bar, use_container_width=True)

        stone_header("FEV1 Distribution by Group", "Box plots highlight median baseline FEV1 and interquartile dispersion.")
        fig_box = px.box(
            df,
            x="smoking_status",
            y="SPXNFEV1",
            color="smoking_status",
            category_orders={"smoking_status": SMOKING_ORDER},
            color_discrete_map=SMOKING_COLORS,
        )
        fig_box.update_layout(showlegend=False, xaxis_title="", yaxis_title="FEV1 (mL)")
        st.plotly_chart(fig_box, use_container_width=True)

    with right:
        stone_header("FEV1 Histogram", "Distribution of baseline forced expiratory volume in milliliters.")
        fig_hist = px.histogram(
            df,
            x="SPXNFEV1",
            color="smoking_status" if split_hist else None,
            barmode="overlay",
            nbins=32,
            opacity=0.72,
            category_orders={"smoking_status": SMOKING_ORDER},
            color_discrete_map=SMOKING_COLORS,
        )
        fig_hist.update_layout(xaxis_title="FEV1 (mL)", yaxis_title="Count")
        st.plotly_chart(fig_hist, use_container_width=True)

        stone_header("Age vs. FEV1", "Lung function naturally declines with age; smoking strata help visualize group shifts.")
        fig_sc = px.scatter(
            df,
            x="age",
            y="SPXNFEV1",
            color="smoking_status",
            opacity=0.55,
            category_orders={"smoking_status": SMOKING_ORDER},
            color_discrete_map=SMOKING_COLORS,
            trendline="ols" if show_trend else None,
            hover_data=["sex", "height", "weight"],
        )
        fig_sc.update_layout(xaxis_title="Age (years)", yaxis_title="FEV1 (mL)")
        st.plotly_chart(fig_sc, use_container_width=True)

    b1, b2 = st.columns(2)
    with b1:
        stone_header("Numeric Correlation Heatmap", "Pairwise Pearson correlations across continuous spirometry and anthropometric fields.")
        num_cols = [c for c in ["age", "height", "weight", "SPXNFEV1"] if c in df.columns]
        corr = df[num_cols].corr().round(2)
        fig_hm = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale=[[0, PALETTE["indigo_mid"]], [0.5, PALETTE["stone"]], [1, PALETTE["gold"]]],
            zmin=-1,
            zmax=1,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with b2:
        stone_header("Descriptive Statistics by Group", "Mean, median, standard deviation, and count of SPXNFEV1 (mL).")
        stats_tbl = (
            df.groupby("smoking_status")["SPXNFEV1"]
            .agg(n="count", mean="mean", median="median", sd="std")
            .reindex(SMOKING_ORDER)
            .round(1)
        )
        st.dataframe(stats_tbl, use_container_width=True)


def page_model_results(df: pd.DataFrame) -> None:
    hero_banner(
        "Model Evaluation",
        "Basic vs. Smoking-Extended Random Forest",
        "Both experiments use RandomForestRegressor inside a scikit-learn Pipeline, identical participants, an 80/20 split, and 5-fold CV.",
    )
    if df.empty or len(df) < 30:
        st.warning("Need at least 30 valid records to train and evaluate both pipelines.")
        return

    with st.spinner("Training Basic and Smoking-extended pipelines..."):
        res = get_model_results_adapter(df)
    b, e = res["basic"], res["extended"]
    st.session_state["best_r2"] = max(b["r2"], e["r2"])
    st.session_state["latest_model_results"] = res

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Basic R²", f"{b['r2']:.3f}", f"CV: {b['cv_mean']:.3f} ± {b['cv_std']:.3f}")
    with c2:
        d_r2 = e["r2"] - b["r2"]
        kpi_card("Extended R²", f"{e['r2']:.3f}", f"Δ R²: {d_r2:+.3f} vs Basic")
    with c3:
        d_mae = e["mae"] - b["mae"]
        kpi_card("Extended MAE", f"{e['mae']:.1f} mL", f"Δ MAE: {d_mae:+.1f} mL (lower is better)")
    with c4:
        d_rmse = e["rmse"] - b["rmse"]
        kpi_card("Extended RMSE", f"{e['rmse']:.1f} mL", f"Δ RMSE: {d_rmse:+.1f} mL")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    comp = pd.DataFrame(
        {
            "Metric": ["MAE (mL)", "RMSE (mL)", "R²"],
            "Basic": [b["mae"], b["rmse"], b["r2"]],
            "Smoking-Extended": [e["mae"], e["rmse"], e["r2"]],
        }
    )
    col_l, col_r = st.columns(2)
    with col_l:
        stone_header("Error Metrics Comparison", "MAE and RMSE on the held-out 20% test set (lower is better).")
        fig_err = px.bar(
            comp[comp["Metric"] != "R²"].melt(id_vars="Metric", var_name="Model", value_name="mL"),
            x="Metric",
            y="mL",
            color="Model",
            barmode="group",
            color_discrete_map={"Basic": PALETTE["indigo_mid"], "Smoking-Extended": PALETTE["gold"]},
            text_auto=".1f",
        )
        st.plotly_chart(fig_err, use_container_width=True)

        stone_header("Residual Distribution (Extended)", "Centered residuals suggest unbiased average predictions; tails indicate remaining variance.")
        residuals = e["y_test"] - e["y_pred"]
        fig_res = px.histogram(x=residuals, nbins=30, color_discrete_sequence=[PALETTE["celadon_dark"]])
        fig_res.add_vline(x=0, line_dash="dash", line_color=PALETTE["ink"])
        fig_res.update_layout(xaxis_title="Residual: Actual − Predicted (mL)", yaxis_title="Count")
        st.plotly_chart(fig_res, use_container_width=True)

    with col_r:
        stone_header("Actual vs. Predicted FEV1 (Extended)", "Points closer to the 45° reference line indicate tighter agreement.")
        lo = float(min(e["y_test"].min(), e["y_pred"].min()))
        hi = float(max(e["y_test"].max(), e["y_pred"].max()))
        fig_ap = go.Figure()
        fig_ap.add_trace(
            go.Scatter(
                x=e["y_test"],
                y=e["y_pred"],
                mode="markers",
                marker=dict(color=PALETTE["gold"], size=6, opacity=0.65),
                name="Test participants",
            )
        )
        fig_ap.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line=dict(color=PALETTE["ink"], dash="dash", width=1.5),
                name="45° Ideal",
            )
        )
        fig_ap.update_layout(xaxis_title="Actual FEV1 (mL)", yaxis_title="Predicted FEV1 (mL)")
        st.plotly_chart(fig_ap, use_container_width=True)

        stone_header("Feature Importance (Extended)", "Relative Gini reduction across Random Forest splits.")
        imp_df = e["importances"].reset_index()
        imp_df.columns = ["feature", "importance"]
        fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", color_discrete_sequence=[PALETTE["indigo_mid"]])
        fig_imp.update_layout(xaxis_title="Importance", yaxis_title="")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown(
        """
        <div class="bs-disclaimer">
            <strong style="color:#F4F1EA;">Interpretation Note:</strong>
            Adding smoking status may yield only a modest change in held-out R² or error because age, sex, and height already explain a large share of baseline FEV1 variance.
            Feature importances reflect statistical association within this NHANES sample—<strong>not</strong> causal effect sizes or clinical risk.
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_prediction(df: pd.DataFrame) -> None:
    hero_banner(
        "Interactive Inference",
        "FEV1 Prediction Sandbox",
        "Estimate baseline FEV1 (mL) for a hypothetical adult profile using the trained Smoking-extended Random Forest pipeline.",
    )
    res = st.session_state.get("latest_model_results")
    if res is None:
        if df.empty or len(df) < 30:
            st.warning("Load a dataset with at least 30 rows first.")
            return
        res = get_model_results_adapter(df)
        st.session_state["latest_model_results"] = res

    with st.form("pred_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (years)", min_value=20, max_value=79, value=40)
        sex = c2.selectbox("Sex", sorted(df["sex"].dropna().unique().tolist()) if "sex" in df.columns else ["Male", "Female"])
        smk = c3.selectbox("Smoking status", SMOKING_ORDER)
        c4, c5 = st.columns(2)
        height = c4.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0)
        weight = c5.number_input("Weight (kg)", min_value=35.0, max_value=200.0, value=72.0)
        submitted = st.form_submit_button("Predict baseline FEV1")

    if submitted:
        row = pd.DataFrame(
            [{"age": age, "sex": sex, "height": height, "weight": weight, "smoking_status": smk}]
        )
        pred_ext = float(res["extended"]["pipeline"].predict(row)[0])
