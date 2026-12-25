"""
BreatheScope — Glassmorphism Streamlit interface
Place this file in the project root beside the DataToolkit/ folder.
The app uses real uploaded/processed data; it does not fabricate patient records.
"""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------
# PAGE + SESSION STATE
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="BreatheScope | Lung Intelligence",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULTS = {
    "theme": "Dark",
    "active_page": "Overview",
    "raw_data": None,
    "clean_data": None,
    "quality_source": None,
    "uploaded_names": [],
    "model_instance": None,
    "model_metrics": None,
    "model_error": None,
    "last_prediction": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------------------------------------------------------------
# THEME + GLASS DESIGN SYSTEM
# ---------------------------------------------------------------------
DARK = st.session_state.theme == "Dark"
if DARK:
    BG = "#08131F"
    SIDEBAR = "#0B1B2A"
    PANEL = "rgba(19, 39, 56, 0.72)"
    PANEL_SOFT = "rgba(22, 47, 65, 0.58)"
    TEXT = "#EDF6F8"
    MUTED = "#9BB0BE"
    BORDER = "rgba(176, 218, 224, 0.13)"
    ACCENT = "#6EE7D2"
    ACCENT_2 = "#8AA8FF"
    GRID = "rgba(180, 210, 220, 0.10)"
else:
    BG = "#EDF4F4"
    SIDEBAR = "#E3EEEE"
    PANEL = "rgba(255, 255, 255, 0.78)"
    PANEL_SOFT = "rgba(255, 255, 255, 0.62)"
    TEXT = "#18313B"
    MUTED = "#607984"
    BORDER = "rgba(52, 104, 112, 0.16)"
    ACCENT = "#087F78"
    ACCENT_2 = "#5875D8"
    GRID = "rgba(52, 104, 112, 0.12)"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {{
        --bs-bg: {BG};
        --bs-sidebar: {SIDEBAR};
        --bs-panel: {PANEL};
        --bs-panel-soft: {PANEL_SOFT};
        --bs-text: {TEXT};
        --bs-muted: {MUTED};
        --bs-border: {BORDER};
        --bs-accent: {ACCENT};
        --bs-accent2: {ACCENT_2};
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
        color: var(--bs-text);
    }}
    .stApp {{
        background:
            radial-gradient(ellipse at 12% 5%, rgba(53, 166, 160, .17), transparent 33%),
            radial-gradient(ellipse at 88% 12%, rgba(103, 125, 226, .16), transparent 30%),
            linear-gradient(145deg, {BG} 0%, {BG} 58%, {'#10283A' if DARK else '#DDEBEA'} 100%);
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    #MainMenu, footer {{ visibility: hidden; }}
    .block-container {{ padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1500px; }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {SIDEBAR} 0%, {BG} 100%);
        border-right: 1px solid var(--bs-border);
    }}
    [data-testid="stSidebar"] * {{ color: var(--bs-text); }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        border: 1px solid transparent;
        border-radius: 13px;
        padding: 8px 12px;
        margin: 3px 0;
        transition: all .2s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: rgba(110, 231, 210, .10);
        border-color: var(--bs-border);
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
        background: rgba(110, 231, 210, .13);
        border-color: rgba(110, 231, 210, .30);
    }}

    h1, h2, h3, h4 {{ font-family: 'Manrope', sans-serif; color: var(--bs-text); }}
    .brand {{
        display:flex; align-items:center; gap:12px; padding: 8px 4px 18px;
    }}
    .brand-mark {{
        width:46px; height:46px; border-radius:15px; display:flex; align-items:center;
        justify-content:center; font-size:24px;
        background: linear-gradient(135deg, rgba(110,231,210,.25), rgba(138,168,255,.22));
        border:1px solid rgba(110,231,210,.30);
        box-shadow: 0 8px 28px rgba(0,0,0,.16);
    }}
    .brand-name {{ font:800 20px 'Manrope'; letter-spacing:-.7px; }}
    .brand-sub {{ color:var(--bs-muted); font-size:10px; letter-spacing:1.7px; text-transform:uppercase; }}

    .eyebrow {{
        color:var(--bs-accent); text-transform:uppercase; letter-spacing:2.2px;
        font-size:10px; font-weight:700; margin-bottom:8px;
    }}
    .hero-title {{
        font:800 clamp(28px, 3vw, 42px) 'Manrope'; letter-spacing:-1.7px;
        line-height:1.12; margin:0; color:var(--bs-text);
    }}
    .hero-copy {{ color:var(--bs-muted); font-size:14px; margin-top:10px; }}
    .topline {{
        display:flex; justify-content:space-between; align-items:center; gap:12px;
        padding: 0 0 18px; border-bottom:1px solid var(--bs-border); margin-bottom:24px;
    }}
    .status-pill {{
        display:inline-flex; align-items:center; gap:7px; padding:7px 12px;
        border:1px solid var(--bs-border); border-radius:30px;
        background:var(--bs-panel-soft); color:var(--bs-muted); font-size:11px;
    }}
    .status-dot {{ width:7px; height:7px; border-radius:50%; background:#6EE7D2; box-shadow:0 0 12px #6EE7D2; }}

    .glass {{
        background:var(--bs-panel); border:1px solid var(--bs-border);
        border-radius:20px; padding:20px 21px;
        box-shadow: 0 14px 38px rgba(0,0,0,.10), inset 0 1px 0 rgba(255,255,255,.035);
        backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    }}
    .glass-soft {{
        background:var(--bs-panel-soft); border:1px solid var(--bs-border);
        border-radius:17px; padding:17px 18px;
        backdrop-filter:blur(14px);
    }}
    .metric-label {{ color:var(--bs-muted); font-size:11px; font-weight:700; letter-spacing:1.1px; text-transform:uppercase; }}
    .metric-value {{ font:800 29px 'Manrope'; letter-spacing:-1px; color:var(--bs-text); margin-top:7px; animation:metricRise .65s ease both; }}
    @keyframes metricRise {{ from {{ opacity:0; transform:translateY(9px); }} to {{ opacity:1; transform:translateY(0); }} }}
    .glass {{ animation:glassIn .55s ease both; }}
    @keyframes glassIn {{ from {{ opacity:0; transform:translateY(7px); }} to {{ opacity:1; transform:translateY(0); }} }}
    .metric-note {{ color:var(--bs-muted); font-size:11px; margin-top:5px; }}
    .section-title {{ font:700 17px 'Manrope'; margin:0 0 4px; }}
    .section-note {{ color:var(--bs-muted); font-size:12px; margin-bottom:15px; }}
    .profile-id {{ color:var(--bs-accent); font:700 11px 'Manrope'; letter-spacing:1px; }}
    .big-number {{ font:800 34px 'Manrope'; letter-spacing:-1px; }}
    .muted {{ color:var(--bs-muted); }}
    .divider {{ height:1px; background:var(--bs-border); margin:18px 0; }}

    div.stButton > button, div.stDownloadButton > button, button[kind="primary"] {{
        border-radius:12px; border:1px solid rgba(110,231,210,.32);
        background:linear-gradient(135deg, rgba(31,153,143,.95), rgba(63,125,159,.95));
        color:white; font-weight:700; padding: .62rem 1rem;
        transition: transform .18s ease, box-shadow .18s ease;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{
        transform:translateY(-2px); box-shadow:0 9px 24px rgba(30,160,150,.22);
        border-color:rgba(110,231,210,.65); color:white;
    }}
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {{
        background:var(--bs-panel-soft); border-color:var(--bs-border); border-radius:11px;
    }}
    input, textarea {{ color:var(--bs-text) !important; }}
    label, [data-testid="stWidgetLabel"] p {{ color:var(--bs-muted) !important; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border:1px solid var(--bs-border); border-radius:14px; overflow:hidden;
    }}
    [data-testid="stFileUploader"] section {{
        background:var(--bs-panel-soft); border:1px dashed rgba(110,231,210,.42);
        border-radius:16px;
    }}
    [data-testid="stTabs"] button {{ color:var(--bs-muted); }}
    [data-testid="stTabs"] button[aria-selected="true"] {{ color:var(--bs-accent); }}
    .stAlert {{ border-radius:13px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# DATA TOOLKIT INTEGRATION (graceful if modules are not in the repo yet)
# ---------------------------------------------------------------------
TOOLKIT_READY = False
TOOLKIT_IMPORT_ERROR = None
try:
    from DataToolkit.data_loader import load_csv, load_excel, load_xpt, merge_data
    from DataToolkit.data_cleaner import clean_dataset
    TOOLKIT_READY = True
except Exception as exc:
    TOOLKIT_IMPORT_ERROR = str(exc)

MODEL_CLASS = None
MODEL_IMPORT_ERROR = None
for module_name in ("DataToolkit.model", "model"):
    try:
        if module_name == "DataToolkit.model":
            from DataToolkit.model import LungFunctionModel as _LungFunctionModel
        else:
            from model import LungFunctionModel as _LungFunctionModel
        MODEL_CLASS = _LungFunctionModel
        break
    except Exception as exc:
        MODEL_IMPORT_ERROR = str(exc)

# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def page_header(kicker, title, subtitle):
    st.markdown(
        f'<div class="eyebrow">{kicker}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<div class="hero-copy">{subtitle}</div>',
        unsafe_allow_html=True,
    )

def glass_metric(label, value, note, icon):
    st.markdown(
        f"""
        <div class="glass">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div class="metric-label">{label}</div>
                <div style="font-size:20px;">{icon}</div>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def plot_layout(fig, height=330):
    fig.update_layout(
        height=height,
        transition_duration=550,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="DM Sans"),
        margin=dict(l=12, r=12, t=38, b=12),
        title_font=dict(size=14, color=TEXT),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=MUTED, size=10),
        ),
        xaxis=dict(
            gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
            tickfont=dict(color=MUTED, size=10), title_font=dict(color=MUTED),
        ),
        yaxis=dict(
            gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
            tickfont=dict(color=MUTED, size=10), title_font=dict(color=MUTED),
        ),
    )
    return fig

def current_data():
    return st.session_state.clean_data

def standardize_for_display(df):
    """Map standard project columns to a consistent display schema."""
    data = df.copy()
    if "participant_id" not in data.columns and "SEQN" in data.columns:
        data = data.rename(columns={"SEQN": "participant_id"})
    if "fev1" not in data.columns and "SPXNFEV1" in data.columns:
        data = data.rename(columns={"SPXNFEV1": "fev1"})
    if "fvc" not in data.columns and "SPXNFVC" in data.columns:
        data = data.rename(columns={"SPXNFVC": "fvc"})
    if "age" not in data.columns and "RIDAGEYR" in data.columns:
        data = data.rename(columns={"RIDAGEYR": "age"})
    if "sex" not in data.columns and "RIAGENDR" in data.columns:
        data = data.rename(columns={"RIAGENDR": "sex"})
    if "height_cm" not in data.columns and "BMXHT" in data.columns:
        data = data.rename(columns={"BMXHT": "height_cm"})
    if "weight_kg" not in data.columns and "BMXWT" in data.columns:
        data = data.rename(columns={"BMXWT": "weight_kg"})
    if "smoking_group" not in data.columns and "smoking_status" in data.columns:
        data = data.rename(columns={"smoking_status": "smoking_group"})
    if "fev1" in data.columns and "fvc" in data.columns:
        data["fev1_fvc_ratio"] = data["fev1"] / data["fvc"].replace(0, np.nan)
    return data

def quality_summary(df):
    missing = df.isna().sum()
    missing_table = pd.DataFrame({
        "Column": missing.index,
        "Missing values": missing.values,
        "Missing %": (missing.values / max(len(df), 1) * 100).round(2),
    })
    id_col = "participant_id" if "participant_id" in df.columns else (
        "SEQN" if "SEQN" in df.columns else None
    )
    duplicates = int(df[id_col].duplicated().sum()) if id_col else 0
    return missing_table.sort_values("Missing values", ascending=False), duplicates, int(missing.sum())

def to_display_labels(df):
    data = df.copy()
    if "sex" in data.columns:
        data["sex"] = data["sex"].replace({1: "Male", 2: "Female"})
    if "race_ethnicity" in data.columns:
        race = {
            1: "Mexican American", 2: "Other Hispanic",
            3: "Non-Hispanic White", 4: "Non-Hispanic Black",
            6: "Non-Hispanic Asian", 7: "Other / Multiracial",
        }
        data["race_ethnicity"] = data["race_ethnicity"].replace(race)
    return data

def load_uploaded_file(upload):
    name = upload.name.lower()
    upload.seek(0)
    if name.endswith(".csv"):
        return load_csv(upload) if TOOLKIT_READY else pd.read_csv(upload)
    if name.endswith(".xlsx"):
        return load_excel(upload) if TOOLKIT_READY else pd.read_excel(upload)
    if name.endswith(".xpt"):
        return load_xpt(upload) if TOOLKIT_READY else pd.read_sas(upload, format="xport")
    raise ValueError(f"Unsupported file: {upload.name}")

def process_uploads(uploaded_files):
    frames = [load_uploaded_file(file) for file in uploaded_files]
    if len(frames) == 1:
        combined = frames[0]
    else:
        if TOOLKIT_READY:
            combined = merge_data(frames)
        else:
            combined = frames[0]
            for frame in frames[1:]:
                combined = combined.merge(frame, on="SEQN", how="inner")
    # Already-standardized/cleaned CSVs can be used directly.
    standardized = standardize_for_display(combined)
    required_clean = {
        "participant_id", "age", "sex", "race_ethnicity",
        "height_cm", "weight_kg", "fev1", "fvc"
    }
    if required_clean.issubset(standardized.columns) and "smoking_group" in standardized.columns:
        return standardized, combined
    if not TOOLKIT_READY:
        raise RuntimeError(
            "These look like raw NHANES files, but DataToolkit could not be imported. "
            "Place the DataToolkit folder beside app.py and try again."
        )
    cleaned = clean_dataset(combined)
    return standardize_for_display(cleaned), combined

def make_prediction_form(model):
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("#### Individual FEV₁ prediction")
    st.caption("Enter a participant profile. Predictions are model estimates, not a diagnosis.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (20–79)", min_value=20, max_value=79, value=35)
        sex_label = c2.selectbox("Sex", ["Male", "Female"])
        race_options = {
            "Mexican American": 1, "Other Hispanic": 2,
            "Non-Hispanic White": 3, "Non-Hispanic Black": 4,
            "Non-Hispanic Asian": 6, "Other / Multiracial": 7,
        }
        race_label = c3.selectbox("Race / ethnicity", list(race_options))
        c4, c5, c6 = st.columns(3)
        height = c4.number_input("Height (cm)", min_value=100.0, max_value=230.0, value=170.0, step=0.5)
        weight = c5.number_input("Weight (kg)", min_value=25.0, max_value=250.0, value=70.0, step=0.5)
        smoking = c6.selectbox("Smoking group", ["Never smoker", "Former smoker", "Current smoker"])
        c7, c8 = st.columns(2)
        start_age = c7.number_input("Age started smoking (if applicable)", min_value=0, max_value=79, value=18)
        quit_age = c8.number_input("Age quit (former smokers)", min_value=0, max_value=79, value=30)
        c9, c10 = st.columns(2)
        cigarettes = c9.number_input("Cigarettes/day when quit", min_value=0, max_value=100, value=10)
        submitted = st.form_submit_button("Generate prediction", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    if submitted:
        try:
            result = model.predict(
                age=int(age),
                sex=1 if sex_label == "Male" else 2,
                race_ethnicity=race_options[race_label],
                height_cm=float(height),
                weight_kg=float(weight),
                smoking_group=smoking,
                age_started=int(start_age) if smoking != "Never smoker" and start_age > 0 else None,
                age_quit=int(quit_age) if smoking == "Former smoker" and quit_age > 0 else None,
                cigarettes_per_day=int(cigarettes) if smoking == "Former smoker" else None,
            )
            st.session_state.last_prediction = result
            st.success("Prediction generated.")
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")
    if st.session_state.last_prediction:
        results = st.session_state.last_prediction
        cols = st.columns(len(results))
        for i, (name, value) in enumerate(results.items()):
            cols[i].metric(f"{name} model · FEV₁", f"{value:,.0f} mL")

# ---------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">🫁</div>
            <div>
                <div class="brand-name">BreatheScope</div>
                <div class="brand-sub">Lung intelligence platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">Workspace</div>', unsafe_allow_html=True)
    PAGES = [
        "Overview", "Patient Explorer", "Data Upload",
        "Data Quality", "Lung Analytics", "AI Predictions", "About"
    ]
    icons = {
        "Overview": "◈", "Patient Explorer": "◎", "Data Upload": "↥",
        "Data Quality": "◇", "Lung Analytics": "⌁",
        "AI Predictions": "✧", "About": "ⓘ",
    }
    selected = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state.active_page),
        format_func=lambda x: f"{icons[x]}   {x}",
        label_visibility="collapsed",
    )
    st.session_state.active_page = selected
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Appearance</div>', unsafe_allow_html=True)
    theme_choice = st.radio(
        "Theme", ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        horizontal=True,
        label_visibility="collapsed",
    )
    if theme_choice != st.session_state.theme:
        st.session_state.theme = theme_choice
        st.rerun()
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">System status</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="status-pill"><span class="status-dot"></span>'
        f'{"DataToolkit connected" if TOOLKIT_READY else "DataToolkit not detected"}</div>',
        unsafe_allow_html=True,
    )
    if current_data() is not None:
        st.caption(f"{len(current_data()):,} participant records in workspace")
    else:
        st.caption("No dataset loaded yet")
    st.caption("BreatheScope · Research workspace")

# ---------------------------------------------------------------------
# TOP BAR
# ---------------------------------------------------------------------
top_left, top_right = st.columns([5, 1])
with top_left:
    st.markdown(
        '<div class="topline"><div class="muted" style="font-size:12px;">'
        'RESEARCH WORKSPACE&nbsp;&nbsp; / &nbsp;&nbsp; NHANES LUNG FUNCTION'
        '</div><div class="status-pill"><span class="status-dot"></span> Workspace ready</div></div>',
        unsafe_allow_html=True,
    )

page = st.session_state.active_page
df = current_data()

# ---------------------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------------------
if page == "Overview":
    page_header("Your respiratory data, in focus", "See the bigger picture.", "A clear view of participant cohorts, spirometry measurements, and data readiness.")
    st.write("")
    if df is None or df.empty:
        st.markdown(
            """
            <div class="glass" style="padding:34px;">
                <div class="eyebrow">Welcome to BreatheScope</div>
                <div style="font:800 27px Manrope;max-width:650px;line-height:1.25;">
                    Turn respiratory datasets into meaningful insight.
                </div>
                <p class="muted" style="max-width:650px;margin-top:12px;">
                    Upload NHANES CSV, XPT, or Excel files to begin. Your dashboard,
                    quality reports, patient explorer, and analytics will populate
                    from your actual data.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Go to data upload  →", use_container_width=False):
            st.session_state.active_page = "Data Upload"
            st.rerun()
    else:
        n = len(df)
        mean_fev1 = df["fev1"].mean() if "fev1" in df else np.nan
        mean_fvc = df["fvc"].mean() if "fvc" in df else np.nan
        ratio = (df["fev1"] / df["fvc"].replace(0, np.nan)).mean() if {"fev1", "fvc"}.issubset(df.columns) else np.nan
        smoking_count = df["smoking_group"].nunique() if "smoking_group" in df else 0
        cols = st.columns(4)
        metrics = [
            ("PARTICIPANTS", f"{n:,}", "Records in current dataset", "👥"),
            ("MEAN FEV₁", f"{mean_fev1:,.0f} mL" if pd.notna(mean_fev1) else "—", "Forced expiratory volume", "🫁"),
            ("MEAN FVC", f"{mean_fvc:,.0f} mL" if pd.notna(mean_fvc) else "—", "Forced vital capacity", "◉"),
            ("SMOKING GROUPS", str(smoking_count), "Distinct categories present", "◌"),
        ]
        for col, item in zip(cols, metrics):
            with col:
                glass_metric(*item)
        st.write("")
        left, right = st.columns([1.55, 1])
        with left:
            st.markdown('<div class="glass"><div class="section-title">Lung function distribution</div><div class="section-note">Participant-level FEV₁ measurements</div>', unsafe_allow_html=True)
            if "fev1" in df:
                fig = px.histogram(df.dropna(subset=["fev1"]), x="fev1", nbins=34, color_discrete_sequence=[ACCENT])
                fig.update_traces(marker_line_width=0, opacity=.88)
                st.plotly_chart(plot_layout(fig, 310), use_container_width=True)
            else:
                st.info("FEV₁ column is not available in this dataset.")
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="glass"><div class="section-title">Cohort composition</div><div class="section-note">Smoking history distribution</div>', unsafe_allow_html=True)
            if "smoking_group" in df:
                counts = df["smoking_group"].fillna("Unknown").value_counts().rename_axis("Group").reset_index(name="Participants")
                fig = px.pie(counts, names="Group", values="Participants", hole=.72, color_discrete_sequence=[ACCENT, ACCENT_2, "#E6B66A", "#A7B6C4"])
                fig.update_traces(textposition="inside", textinfo="percent")
                st.plotly_chart(plot_layout(fig, 310), use_container_width=True)
            else:
                st.info("Smoking group is not available.")
            st.markdown("</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="glass"><div class="section-title">Recent participant records</div><div class="section-note">A quick preview of the active dataset</div>', unsafe_allow_html=True)
        st.dataframe(to_display_labels(df.head(8)), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# PATIENT EXPLORER
# ---------------------------------------------------------------------
elif page == "Patient Explorer":
    page_header("Participant records", "Patient explorer.", "Search individual records and inspect their available demographic and spirometry measurements.")
    if df is None or df.empty:
        st.info("Upload or process a dataset first.")
    else:
        id_col = "participant_id" if "participant_id" in df.columns else df.columns[0]
        ids = df[id_col].dropna().astype(str).unique().tolist()
        selected_id = st.selectbox("Select participant ID", ids)
        record = df[df[id_col].astype(str) == selected_id].iloc[0]
        display_record = to_display_labels(record.to_frame().T).iloc[0]
        st.markdown(f'<div class="glass"><div class="profile-id">PARTICIPANT PROFILE</div><div class="big-number">{selected_id}</div><div class="muted">Individual record · {len(df):,} records in cohort</div></div>', unsafe_allow_html=True)
        st.write("")
        col1, col2, col3 = st.columns(3)
        for col, field, label, unit in [
            (col1, "age", "Age", "years"),
            (col2, "height_cm", "Height", "cm"),
            (col3, "weight_kg", "Weight", "kg"),
        ]:
            value = display_record.get(field, np.nan)
            with col:
                glass_metric(label.upper(), f"{value:.1f}" if pd.notna(value) and isinstance(value, (int, float, np.number)) else str(value) if pd.notna(value) else "—", unit, "◈")
        st.write("")
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="glass"><div class="section-title">Demographics</div>', unsafe_allow_html=True)
            demo_cols = [c for c in ["sex", "race_ethnicity", "bmi", "smoking_group"] if c in display_record.index]
            st.dataframe(pd.DataFrame({"Attribute": demo_cols, "Value": [display_record[c] for c in demo_cols]}), hide_index=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="glass"><div class="section-title">Spirometry</div>', unsafe_allow_html=True)
            lung_cols = [c for c in ["fev1", "fvc", "fev1_fvc_ratio", "fev1_quality", "fvc_quality"] if c in display_record.index]
            st.dataframe(pd.DataFrame({"Measurement": lung_cols, "Value": [display_record[c] for c in lung_cols]}), hide_index=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with st.expander("View complete participant record"):
            st.json({k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in display_record.to_dict().items()})

# ---------------------------------------------------------------------
# DATA UPLOAD
# ---------------------------------------------------------------------
elif page == "Data Upload":
    page_header("Data ingestion", "Bring your data in.", "Upload one standardized dataset or the NHANES component files used by the BreatheScope pipeline.")
    st.markdown('<div class="glass"><div class="section-title">Dataset intake</div><div class="section-note">Supported formats: CSV · XPT · XLSX</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose dataset files", type=["csv", "xpt", "xlsx"], accept_multiple_files=True, help="For raw NHANES data, select the related demographic, body-measure, smoking, and spirometry files together.")
    if uploaded:
        file_info = pd.DataFrame([{"File": f.name, "Size": f"{f.size/1024:.1f} KB", "Format": f.name.rsplit(".", 1)[-1].upper()} for f in uploaded])
        st.dataframe(file_info, use_container_width=True, hide_index=True)
        if st.button("Process dataset", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading, merging, and preparing your dataset..."):
                    clean, raw = process_uploads(uploaded)
                    st.session_state.clean_data = clean
                    st.session_state.raw_data = raw
                    st.session_state.quality_source = raw
                    st.session_state.uploaded_names = [f.name for f in uploaded]
                    st.session_state.model_instance = None
                    st.session_state.model_metrics = None
                st.success(f"Dataset ready — {len(clean):,} participant records.")
                st.balloons()
            except Exception as exc:
                st.error(f"Processing failed: {exc}")
                st.caption("Check that the selected files belong to the same NHANES cycle and include the required columns.")
    else:
        st.markdown('<div class="muted" style="padding:14px 0;">No files selected. Your existing workspace data will remain unchanged.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    if df is not None:
        st.write("")
        st.markdown('<div class="glass"><div class="section-title">Active dataset</div>', unsafe_allow_html=True)
        st.write(f"**{len(df):,}** records · **{len(df.columns)}** columns")
        st.caption("Files: " + (", ".join(st.session_state.uploaded_names) if st.session_state.uploaded_names else "Loaded dataset"))
        st.dataframe(df.head(6), use_container_width=True, hide_index=True)
        st.download_button("Download active dataset (CSV)", df.to_csv(index=False).encode("utf-8"), "breathescope_processed_data.csv", "text/csv")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# DATA QUALITY
# ---------------------------------------------------------------------
elif page == "Data Quality":
    page_header("Validation & integrity", "Know your data.", "Inspect missingness, duplicate identifiers, and structural completeness before analysis.")
    if df is None or df.empty:
        st.info("Upload or process a dataset to generate its quality report.")
    else:
        missing_table, duplicates, missing_total = quality_summary(df)
        complete_cells = int(df.size - missing_total)
        completeness = 100 * complete_cells / max(df.size, 1)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            glass_metric("RECORDS", f"{len(df):,}", "Rows in active dataset", "▤")
        with c2: glass_metric("MISSING CELLS", f"{missing_total:,}", "Across all columns", "◇")
        with c3: glass_metric("DUPLICATE IDS", f"{duplicates:,}", "Repeated participant identifiers", "◎")
        with c4: glass_metric("COMPLETENESS", f"{completeness:.1f}%", "Non-missing cells", "✓")
        st.write("")
        left, right = st.columns([1.3, 1])
        with left:
            st.markdown('<div class="glass"><div class="section-title">Missing values by column</div><div class="section-note">Highest missingness first</div>', unsafe_allow_html=True)
            chart_data = missing_table.head(14).sort_values("Missing values")
            fig = px.bar(chart_data, x="Missing values", y="Column", orientation="h", color="Missing %", color_continuous_scale=["#55C7B4", "#8AA8FF"])
            st.plotly_chart(plot_layout(fig, 390), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="glass"><div class="section-title">Integrity checks</div><div class="section-note">Basic structural checks on the active dataset</div>', unsafe_allow_html=True)
            checks = [
                ("Dataset loaded", True, "Active dataframe available"),
                ("Participant ID present", "participant_id" in df.columns, "Identifier column"),
                ("Duplicate IDs absent", duplicates == 0, f"{duplicates:,} duplicates"),
                ("FEV₁ available", "fev1" in df.columns, "Target measurement"),
                ("FVC available", "fvc" in df.columns, "Target measurement"),
            ]
            for label, passed, detail in checks:
                color = "#6EE7D2" if passed else "#E6B66A"
                symbol = "✓" if passed else "!"
                st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:center;padding:12px 0;border-bottom:1px solid {BORDER};"><div><b>{label}</b><div class="muted" style="font-size:11px;">{detail}</div></div><div style="color:{color};font-size:20px;font-weight:800;">{symbol}</div></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="glass"><div class="section-title">Column-level quality report</div>', unsafe_allow_html=True)
        st.dataframe(missing_table, use_container_width=True, hide_index=True)
        st.download_button("Export quality report (CSV)", missing_table.to_csv(index=False).encode("utf-8"), "breathescope_quality_report.csv", "text/csv")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# LUNG ANALYTICS
# ---------------------------------------------------------------------
elif page == "Lung Analytics":
    page_header("Exploratory analysis", "Understand respiratory patterns.", "Explore distributions and associations in the active participant cohort.")
    if df is None or df.empty:
        st.info("Upload or process a dataset to unlock lung analytics.")
    else:
        available = [c for c in ["fev1", "fvc", "fev1_fvc_ratio"] if c in df.columns]
        if not available:
            st.warning("No supported spirometry measurements found.")
        else:
            metric = st.selectbox("Primary measurement", available, format_func=lambda x: {"fev1": "FEV₁ · mL", "fvc": "FVC · mL", "fev1_fvc_ratio": "FEV₁ / FVC ratio"}.get(x, x))
            numeric = pd.to_numeric(df[metric], errors="coerce").dropna()
            c1, c2, c3 = st.columns(3)
            with c1: glass_metric("MEAN", f"{numeric.mean():,.2f}", "Selected measurement", "∿")
            with c2: glass_metric("MEDIAN", f"{numeric.median():,.2f}", "50th percentile", "◉")
            with c3: glass_metric("STANDARD DEVIATION", f"{numeric.std():,.2f}", "Population spread", "⌁")
            st.write("")
            tab1, tab2, tab3 = st.tabs(["Distribution", "Smoking comparison", "Associations"])
            with tab1:
                a, b = st.columns(2)
                with a:
                    fig = px.histogram(df, x=metric, nbins=35, marginal="box", color_discrete_sequence=[ACCENT], title="Measurement distribution")
                    st.plotly_chart(plot_layout(fig, 360), use_container_width=True)
                with b:
                    fig = px.ecdf(df, x=metric, color_discrete_sequence=[ACCENT_2], title="Cumulative distribution")
                    st.plotly_chart(plot_layout(fig, 360), use_container_width=True)
            with tab2:
                if "smoking_group" in df.columns:
                    fig = px.box(df, x="smoking_group", y=metric, color="smoking_group", points="outliers", title=f"{metric.upper()} by smoking group", color_discrete_sequence=[ACCENT, ACCENT_2, "#E6B66A", "#A7B6C4"])
                    st.plotly_chart(plot_layout(fig, 390), use_container_width=True)
                    summary = df.groupby("smoking_group", dropna=False)[metric].agg(["count", "mean", "median", "std"]).reset_index()
                    st.dataframe(summary, use_container_width=True, hide_index=True)
                else:
                    st.info("Smoking group is not present in this dataset.")
            with tab3:
                if {"age", metric}.issubset(df.columns):
                    fig = px.scatter(df, x="age", y=metric, color="smoking_group" if "smoking_group" in df.columns else None, opacity=.62, title=f"Age vs {metric.upper()}")
                    st.plotly_chart(plot_layout(fig, 390), use_container_width=True)
                else:
                    st.info("Age is not present, so the association plot cannot be generated.")

# ---------------------------------------------------------------------
# AI PREDICTIONS
# ---------------------------------------------------------------------
elif page == "AI Predictions":
    page_header("Machine learning", "Prediction studio.", "Compare the basic and smoking-extended Random Forest models.")
    if MODEL_CLASS is None:
        st.warning("The model module was not found. Place the team's model.py in the project root or DataToolkit folder.")
        if MODEL_IMPORT_ERROR:
            st.caption(f"Import detail: {MODEL_IMPORT_ERROR}")
    elif df is None or df.empty:
        st.info("Load a cleaned dataset before training the prediction models.")
    else:
        st.markdown('<div class="glass"><div class="section-title">Model training</div><div class="section-note">Training uses the active cleaned dataset. The model requires at least 1,000 usable records.</div>', unsafe_allow_html=True)
        st.write(f"**{len(df):,}** records available")
        if st.button("Train / refresh both models", type="primary", use_container_width=True):
            try:
                with st.spinner("Training Random Forest models and evaluating cross-validation..."):
                    model = MODEL_CLASS()
                    metrics = model.train(df.copy())
                    st.session_state.model_instance = model
                    st.session_state.model_metrics = metrics
                    st.session_state.model_error = None
                st.success("Both model experiments completed.")
            except Exception as exc:
                st.session_state.model_error = str(exc)
                st.error(f"Model training failed: {exc}")
        if st.session_state.model_error:
            st.error(st.session_state.model_error)
        st.markdown("</div>", unsafe_allow_html=True)
        metrics = st.session_state.model_metrics
        model = st.session_state.model_instance
        if metrics is not None:
            st.write("")
            st.markdown('<div class="glass"><div class="section-title">Model performance</div><div class="section-note">Held-out test metrics and five-fold cross-validation RMSE</div>', unsafe_allow_html=True)
            metrics_display = metrics.reset_index()
            st.dataframe(metrics_display.round(3), use_container_width=True, hide_index=True)
            if {"experiment", "RMSE"}.issubset(metrics_display.columns):
                fig = px.bar(metrics_display, x="experiment", y="RMSE", color="experiment", text_auto=".1f", title="Test RMSE comparison · lower is better", color_discrete_sequence=[ACCENT, ACCENT_2])
                st.plotly_chart(plot_layout(fig, 300), use_container_width=True)
            st.download_button("Download model metrics (CSV)", metrics_display.to_csv(index=False).encode("utf-8"), "breathescope_model_metrics.csv", "text/csv")
            st.markdown("</div>", unsafe_allow_html=True)
            st.write("")
            make_prediction_form(model)
        else:
            st.caption("Train the models to unlock individual FEV₁ predictions.")

# ---------------------------------------------------------------------
# ABOUT
# ---------------------------------------------------------------------
elif page == "About":
    page_header("Platform information", "Built for clearer insight.", "BreatheScope brings NHANES ingestion, data quality, lung-function analytics, and machine learning into one workspace.")
    st.markdown(
        """
        <div class="glass">
            <div class="section-title">The BreatheScope workflow</div>
            <div class="divider"></div>
            <b>01 · Ingest</b><p class="muted">Load NHANES CSV, XPT, or Excel component datasets.</p>
            <b>02 · Prepare</b><p class="muted">Merge and clean records with the DataToolkit pipeline.</p>
            <b>03 · Validate</b><p class="muted">Inspect missingness, duplicate identifiers, and structural integrity.</p>
            <b>04 · Explore</b><p class="muted">Analyze FEV₁, FVC, age, and smoking-group patterns.</p>
            <b>05 · Predict</b><p class="muted">Compare basic and smoking-extended Random Forest models.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="glass"><div class="eyebrow">Member 1</div><div class="section-title">Data toolkit</div><p class="muted">Loading, merging, cleaning, validation, logging, and participant entry.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="glass"><div class="eyebrow">Member 2</div><div class="section-title">Machine learning</div><p class="muted">Basic and smoking-extended lung-function models, evaluation, and predictions.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="glass"><div class="eyebrow">Member 3</div><div class="section-title">Pipeline & interface</div><p class="muted">Workflow orchestration, Streamlit experience, charts, controls, and downloads.</p></div>', unsafe_allow_html=True)

st.markdown(
    f'<div style="text-align:center;color:{MUTED};font-size:10px;padding:34px 0 5px;letter-spacing:1.2px;">'
    'BREATHESCOPE  ·  LUNG FUNCTION ANALYTICS  ·  RESEARCH USE ONLY'
    '</div>',
    unsafe_allow_html=True,
)
