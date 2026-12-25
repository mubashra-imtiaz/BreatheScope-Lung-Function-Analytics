"""BreatheScope Streamlit app — Soft Tactile Claymorphic UI (run: streamlit run app.py)."""
import json

import matplotlib as mpl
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

st.set_page_config(
    page_title="BreatheScope",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEX = {1: "Male", 2: "Female"}
GROUPS = ["Never smoker", "Former smoker", "Current smoker"]
REQUIRED = ["age", "sex", "race_ethnicity", "smoking_group", "fev1", "fvc"]

NAVY_DEEP = "#18333A"
NAVY_INK = "#162A30"
SLATE_CARD = "#F4F7F5"
SLATE_TEXT = "#456066"
TEAL_ACCENT = "#2BA69A"
GROUP_COLORS = {
    "Never smoker": "#2BA69A",
    "Former smoker": "#2B5668",
    "Current smoker": "#E59A6B",
}

mpl.rcParams.update({
    "figure.facecolor": SLATE_CARD,
    "axes.facecolor": SLATE_CARD,
    "savefig.facecolor": SLATE_CARD,
    "figure.dpi": 130,
    "figure.figsize": (6.4, 4.1),
    "font.family": "sans-serif",
    "font.sans-serif": ["Plus Jakarta Sans", "Outfit", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "text.color": NAVY_INK,
    "axes.labelcolor": SLATE_TEXT,
    "axes.labelsize": 9.2,
    "axes.labelweight": 600,
    "axes.labelpad": 8,
    "axes.titlecolor": NAVY_INK,
    "axes.titlesize": 12.2,
    "axes.titleweight": 700,
    "axes.titlelocation": "left",
    "axes.titlepad": 13,
    "axes.edgecolor": "#C9D8D5",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#DCE7E4",
    "grid.linestyle": "--",
    "grid.linewidth": 0.75,
    "grid.alpha": 0.9,
    "xtick.color": SLATE_TEXT,
    "ytick.color": SLATE_TEXT,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 7,
    "ytick.major.pad": 6,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D3E0DD",
    "legend.framealpha": 0.95,
    "legend.fontsize": 8.3,
    "legend.borderpad": 0.55,
    "legend.handlelength": 1.4,
})

CSS_RULES = [
    "@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');",
    ":root {",
    "  color-scheme: light;",
    "  --bs-canvas-mint: #CFEAE6; --bs-canvas-ivory: #F7F4EF; --bs-canvas-peach: #F7D8C4;",
    "  --bs-navy-1: #284C56; --bs-navy-2: #1D3B44; --bs-navy-3: #142B32;",
    "  --bs-hero-1: #2AA69A; --bs-hero-2: #1F7F7A;",
    "  --bs-card: #F4F7F5; --bs-card-hi: #FFFFFF; --bs-card-lo: #E4ECE9;",
    "  --bs-teal-1: #34B5A8; --bs-teal-2: #22877E;",
    "  --bs-mint-1: #D9F1EC; --bs-mint-2: #BCE3DC;",
    "  --bs-ice-1: #E6F0F3; --bs-ice-2: #CFE0E6;",
    "  --bs-sky-1: #FBE8DC; --bs-sky-2: #F2CEB8;",
    "  --bs-peri-1: #DCE9F2; --bs-peri-2: #C2D7E6;",
    "  --bs-gold: #E59A6B;",
    "  --bs-ink: #162A30; --bs-ink-soft: #2D4A52; --bs-ink-muted: #567077;",
    "  --bs-on-dark: #F3FAF8; --bs-on-dark-muted: #B6D1CE;",
    "  --bs-font-display: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;",
    "  --bs-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;",
    "  --bs-clay-shadow: 10px 14px 26px rgba(34,62,68,0.14), -6px -6px 16px rgba(255,255,255,0.85), inset 1px 1px 2px rgba(255,255,255,0.90);",
    "  --bs-clay-shadow-sm: 6px 8px 16px rgba(34,62,68,0.12), -4px -4px 12px rgba(255,255,255,0.80), inset 1px 1px 1px rgba(255,255,255,0.82);",
    "  --bs-clay-inset: inset 3px 4px 8px rgba(32,60,68,0.14), inset -2px -3px 6px rgba(255,255,255,0.88);",
    "  --bs-ease: cubic-bezier(0.22, 1, 0.36, 1);",
    "}",
    "@keyframes bsClayRise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }",
    "html, body, .stApp, [data-testid='stAppViewContainer'] { color-scheme: light !important; color: var(--bs-ink) !important; font-family: var(--bs-font-sans) !important; background-color: var(--bs-canvas-ivory) !important; }",
    "[data-testid='stAppViewContainer'] { background-image: radial-gradient(760px 520px at 10% 10%, rgba(162,224,214,0.55), transparent 62%), radial-gradient(780px 540px at 94% 14%, rgba(247,206,179,0.58), transparent 60%), linear-gradient(135deg, var(--bs-canvas-mint) 0%, var(--bs-canvas-ivory) 52%, var(--bs-canvas-peach) 100%) !important; background-attachment: fixed !important; }",
    "[data-testid='stMain'], .main { background: transparent !important; }",
    "[data-testid='stMainBlockContainer'], .block-container { max-width: 1240px !important; padding: 1.65rem 2rem 3rem 2rem !important; }",
    "[data-testid='stHeader'] { background: rgba(247,244,239,0.76) !important; backdrop-filter: blur(12px) !important; }",
    "[data-testid='stDecoration'] { background: linear-gradient(90deg, var(--bs-teal-1), var(--bs-gold), var(--bs-navy-1)) !important; height: 3px !important; }",
    "[data-testid='stMain'] h1, [data-testid='stMain'] h2, [data-testid='stMain'] h3 { font-family: var(--bs-font-display) !important; color: var(--bs-ink) !important; font-weight: 600 !important; }",
    "[data-testid='stMain'] p, [data-testid='stMain'] li, [data-testid='stMain'] label, [data-testid='stMain'] [data-testid='stWidgetLabel'] p { color: var(--bs-ink) !important; }",
    "[data-testid='stSidebar'] { background: linear-gradient(180deg, var(--bs-navy-1) 0%, var(--bs-navy-2) 56%, var(--bs-navy-3) 100%) !important; border-right: 1px solid rgba(255,255,255,0.16) !important; }",
    "[data-testid='stSidebar'] h2 { font-size: 0.72rem !important; text-transform: uppercase !important; letter-spacing: 0.14em !important; color: #9ED1CC !important; border-top: 1px solid rgba(255,255,255,0.12) !important; padding-top: 0.9rem !important; }",
    "[data-testid='stSidebar'] p, [data-testid='stSidebar'] label, [data-testid='stSidebar'] [data-testid='stWidgetLabel'] p { color: var(--bs-on-dark-muted) !important; }",
    "[data-testid='stSidebar'] [data-testid='stRadio'] > [data-testid='stWidgetLabel'] { display: none !important; }",
    "[data-testid='stSidebar'] [data-testid='stRadio'] [role='radiogroup'] label { padding: 0.6rem 0.85rem !important; border-radius: 14px !important; }",
    "[data-testid='stSidebar'] [data-testid='stRadio'] [role='radiogroup'] label:has(input:checked) { background: linear-gradient(180deg, #F6FBF9 0%, #CBE8E3 100%) !important; box-shadow: 0 8px 16px rgba(8,22,26,0.30) !important; }",
    "[data-testid='stSidebar'] [data-testid='stRadio'] [role='radiogroup'] label:has(input:checked) p { color: #142B32 !important; font-weight: 700 !important; }",
    ".bs-profile { display: flex; flex-direction: column; align-items: center; text-align: center; padding: 0.25rem 0 1rem 0; margin-bottom: 0.75rem; border-bottom: 1px solid rgba(255,255,255,0.12); }",
    ".bs-avatar { width: 72px; height: 72px; border-radius: 50%; display: flex; align-items: center; justify-content: center; background: radial-gradient(circle at 30% 25%, #47B7AC, #1F6C68 72%, #13393E 100%); border: 2px solid rgba(235,250,247,0.36); margin-bottom: 0.65rem; }",
    ".bs-profile-name { font-family: var(--bs-font-display); font-size: 1.28rem; font-weight: 600; color: var(--bs-on-dark); }",
    ".bs-profile-sub { font-size: 0.72rem; color: #A8CAC7; }",
    ".bs-status-chip { margin-top: 0.6rem; display: inline-flex; align-items: center; gap: 0.42rem; padding: 0.28rem 0.72rem; border-radius: 999px; font-size: 0.70rem; font-weight: 600; color: #E2F5F2; background: rgba(12,30,36,0.45); border: 1px solid rgba(255,255,255,0.16); }",
    ".bs-status-chip--custom { color: #FFE4D1; border-color: rgba(229,154,107,0.55); background: rgba(229,154,107,0.20); }",
    ".bs-status-dot { width: 6px; height: 6px; border-radius: 50%; background: #5CD6CA; }",
    ".bs-status-chip--custom .bs-status-dot { background: var(--bs-gold); }",
    ".bs-sidebar-card { margin-top: 1.35rem; padding: 0.9rem; border-radius: 16px; background: rgba(12,28,34,0.54); border: 1px solid rgba(255,255,255,0.12); text-align: center; font-size: 0.73rem; color: #B4D1CE; }",
    ".bs-sidebar-card strong { display: block; color: #F2FAF8; font-family: var(--bs-font-display); font-size: 0.86rem; margin-bottom: 0.2rem; }",
    ".bs-topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem; margin-bottom: 1rem; animation: bsClayRise 320ms var(--bs-ease) both; }",
    ".bs-topbar-title { font-family: var(--bs-font-display); font-size: clamp(1.65rem,2.3vw,2.05rem); font-weight: 700; color: var(--bs-ink); margin: 0; }",
    ".bs-topbar-pill { padding: 0.42rem 0.95rem; border-radius: 999px; background: var(--bs-card-hi); color: var(--bs-ink-soft); font-size: 0.77rem; font-weight: 600; box-shadow: var(--bs-clay-shadow-sm); }",
    ".bs-hero { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1.25rem; padding: 1.55rem 1.85rem; margin-bottom: 1.35rem; border-radius: 24px; background: linear-gradient(135deg, var(--bs-hero-1) 0%, var(--bs-hero-2) 100%); border: 1px solid rgba(255,255,255,0.42); box-shadow: 12px 16px 30px rgba(27,74,72,0.24); }",
    ".bs-hero-eyebrow { font-size: 0.69rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.14em; color: #DDF7F3; margin-bottom: 0.35rem; }",
    ".bs-hero-title { font-family: var(--bs-font-display); font-size: clamp(1.38rem,2.2vw,1.82rem); font-weight: 600; color: #FFFFFF; margin: 0; }",
    ".bs-hero-sub { font-size: 0.90rem; color: #E7F7F5; margin: 0.42rem 0 0 0; }",
    ".bs-hero-badge { padding: 0.58rem 1.15rem; border-radius: 999px; background: rgba(255,255,255,0.92); color: var(--bs-navy-2); font-size: 0.80rem; font-weight: 700; }",
    ".bs-clay-kpi { border-radius: 22px; padding: 1.15rem 1.25rem; border: 1px solid rgba(255,255,255,0.82); box-shadow: var(--bs-clay-shadow); animation: bsClayRise 440ms var(--bs-ease) both; }",
    ".bs-clay-kpi--mint { background: linear-gradient(145deg, var(--bs-mint-1), var(--bs-mint-2)); }",
    ".bs-clay-kpi--ice { background: linear-gradient(145deg, var(--bs-ice-1), var(--bs-ice-2)); }",
    ".bs-clay-kpi--sky { background: linear-gradient(145deg, var(--bs-sky-1), var(--bs-sky-2)); }",
    ".bs-clay-icon { width: 42px; height: 42px; border-radius: 14px; display: inline-flex; align-items: center; justify-content: center; margin-bottom: 0.72rem; background: linear-gradient(145deg, #FFFFFF, #E5F0EE); }",
    ".bs-clay-kpi-label { font-size: 0.80rem; font-weight: 600; color: #26434B; }",
    ".bs-clay-kpi-value { font-family: var(--bs-font-display); font-size: clamp(1.65rem,2.2vw,2.1rem); font-weight: 700; color: #11242B; margin-top: 0.18rem; font-variant-numeric: tabular-nums; }",
    ".bs-clay-kpi-detail { font-size: 0.74rem; color: #3B5A63; margin-top: 0.25rem; }",
    "[data-testid='stMetric'] { background: linear-gradient(145deg, var(--bs-card-hi), var(--bs-ice-1)) !important; border: 1px solid rgba(255,255,255,0.85) !important; border-radius: 22px !important; padding: 1.05rem 1.2rem !important; box-shadow: var(--bs-clay-shadow) !important; }",
    ".bs-section-label { display: flex; align-items: center; justify-content: space-between; font-family: var(--bs-font-display); font-size: 1.04rem; font-weight: 600; color: var(--bs-ink); margin: 1.35rem 0 0.58rem 0; }",
    ".bs-section-note { font-family: var(--bs-font-sans); font-size: 0.74rem; color: var(--bs-ink-muted); background: rgba(255,255,255,0.75); padding: 0.24rem 0.72rem; border-radius: 999px; }",
    ".bs-legend-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 1.1rem; padding: 0.62rem 1rem; margin: 1rem 0 0.2rem 0; border-radius: 16px; background: linear-gradient(145deg, #FFFFFF, var(--bs-card)); box-shadow: var(--bs-clay-shadow-sm); font-size: 0.80rem; }",
    ".bs-legend-cap { font-size: 0.69rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.11em; color: var(--bs-ink-muted); }",
    ".bs-legend-chip { display: inline-flex; align-items: center; gap: 0.42rem; color: var(--bs-ink); font-weight: 600; }",
    ".bs-dot { width: 11px; height: 11px; border-radius: 50%; }",
    "[data-testid='stVerticalBlock']:has(> [data-testid='stElementContainer'] .bs-clay-marker) { background: linear-gradient(155deg, #FFFFFF 0%, var(--bs-card) 100%) !important; border: 1px solid rgba(255,255,255,0.86) !important; border-radius: 24px !important; padding: 0.9rem 1rem 0.85rem 1rem !important; margin-bottom: 1.05rem !important; box-shadow: var(--bs-clay-shadow) !important; }",
    ".bs-clay-marker { display: none; }",
    "[data-testid='stDataFrame'] { background: linear-gradient(155deg, #FFFFFF 0%, var(--bs-card) 100%) !important; border-radius: 20px !important; padding: 0.5rem !important; box-shadow: var(--bs-clay-shadow) !important; }",
    "[data-testid='stMain'] [data-testid='stButton'] > button[kind='primary'], [data-testid='stMain'] [data-testid='stDownloadButton'] > button { background: linear-gradient(180deg, var(--bs-teal-1) 0%, var(--bs-teal-2) 100%) !important; color: #FFFFFF !important; border-radius: 999px !important; padding: 0.56rem 1.35rem !important; }",
    "[data-testid='stMain'] [data-testid='stDownloadButton'] > button p, [data-testid='stMain'] [data-testid='stButton'] > button[kind='primary'] p { color: #FFFFFF !important; }",
    "[data-testid='stFileUploaderDropzone'] { background: linear-gradient(145deg, #FFFFFF, var(--bs-mint-1)) !important; border: 2px dashed rgba(34,135,126,0.45) !important; border-radius: 22px !important; }",
    "[data-testid='stExpander'], [data-testid='stForm'] { background: linear-gradient(155deg, #FFFFFF, var(--bs-card)) !important; border-radius: 22px !important; box-shadow: var(--bs-clay-shadow) !important; }",
    "[data-testid='stAlert'], [data-baseweb='notification'] { background: linear-gradient(145deg, #FFFFFF, var(--bs-mint-1)) !important; border-left: 4px solid var(--bs-teal-2) !important; border-radius: 16px !important; color: var(--bs-ink) !important; }",
    ".bs-empty-card, .bs-dl-card { background: linear-gradient(145deg, #FFFFFF, var(--bs-card)); border-radius: 22px; box-shadow: var(--bs-clay-shadow); }",
    ".bs-empty-card { padding: 2rem 1.5rem; text-align: center; margin: 0.9rem 0; }",
    ".bs-empty-title { font-family: var(--bs-font-display); font-size: 1.24rem; font-weight: 600; color: var(--bs-ink); margin: 0; }",
    ".bs-empty-body { font-size: 0.87rem; color: var(--bs-ink-muted); margin: 0.42rem auto 0 auto; max-width: 48ch; }",
    ".bs-dl-card { padding: 1.2rem 1.35rem; margin-bottom: 0.8rem; }",
    ".bs-dl-tag { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em; color: var(--bs-teal-2); }",
    ".bs-dl-title { font-family: var(--bs-font-display); font-size: 1.18rem; font-weight: 600; color: var(--bs-ink); margin: 0.25rem 0; }",
    ".bs-dl-desc { font-size: 0.84rem; color: var(--bs-ink-muted); margin: 0; }",
]
CUSTOM_CSS = "<style>\n" + "\n".join(CSS_RULES) + "\n</style>"

_ICONS = {
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "lungs": '<path d="M12 3v9"/><path d="M12 12c-1.8 0-3.2 1.2-3.9 3.1C7.4 17 6.3 20 4.5 20c-1.4 0-2.1-1.3-2-3.3.1-2.5 1.1-5.6 2.8-7.4C6.6 8 8 8 9.2 9.4"/><path d="M12 12c1.8 0 3.2 1.2 3.9 3.1.7 1.9 1.8 4.9 3.6 4.9 1.4 0 2.1-1.3 2-3.3-.1-2.5-1.1-5.6-2.8-7.4C17.4 8 16 8 14.8 9.4"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
    "copy": '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "db": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
}


def _svg(name, color="#22877E", size=20):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{_ICONS[name]}</svg>'
    )


def _topbar(title, pill_text):
    st.markdown(
        f'<div class="bs-topbar"><h1 class="bs-topbar-title">{title}</h1>'
        f'<span class="bs-topbar-pill">{pill_text}</span></div>',
        unsafe_allow_html=True,
    )


def _hero_card(eyebrow, title, subtitle, badge_text):
    st.markdown(
        f'<div class="bs-hero"><div><div class="bs-hero-eyebrow">{eyebrow}</div>'
        f'<h2 class="bs-hero-title">{title}</h2><p class="bs-hero-sub">{subtitle}</p></div>'
        f'<div class="bs-hero-badge">{badge_text}</div></div>',
        unsafe_allow_html=True,
    )


def _clay_kpi(label, value, detail, icon="lungs", tone="mint"):
    st.markdown(
        f'<div class="bs-clay-kpi bs-clay-kpi--{tone}"><div class="bs-clay-icon">{_svg(icon)}</div>'
        f'<div class="bs-clay-kpi-label">{label}</div><div class="bs-clay-kpi-value">{value}</div>'
        f'<div class="bs-clay-kpi-detail">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def _section_label(text, note=None):
    note_html = f'<span class="bs-section-note">{note}</span>' if note else ""
    st.markdown(f'<div class="bs-section-label"><span>{text}</span>{note_html}</div>', unsafe_allow_html=True)


def _group_legend():
    chips = "".join(
        f'<span class="bs-legend-chip"><span class="bs-dot" style="background:{GROUP_COLORS[name]};"></span>{name}</span>'
        for name in GROUPS
    )
    st.markdown(f'<div class="bs-legend-bar"><span class="bs-legend-cap">Smoking group key</span>{chips}</div>', unsafe_allow_html=True)


def _empty_card(title, body):
    st.markdown(
        f'<div class="bs-empty-card"><p class="bs-empty-title">{title}</p>'
        f'<p class="bs-empty-body">{body}</p></div>',
        unsafe_allow_html=True,
    )


def _render_sidebar_brand(using_custom):
    chip_cls = "bs-status-chip bs-status-chip--custom" if using_custom else "bs-status-chip"
    chip_txt = "Custom CSV active" if using_custom else "NHANES 2011-12"
    st.sidebar.markdown(
        f'<div class="bs-profile"><div class="bs-avatar">{_svg("lungs", color="#EBF9F7", size=30)}</div>'
        f'<div class="bs-profile-name">BreatheScope</div><div class="bs-profile-sub">Lung-Function Analytics</div>'
        f'<div class="{chip_cls}"><span class="bs-status-dot"></span><span>{chip_txt}</span></div></div>',
        unsafe_allow_html=True,
    )


def _render_sidebar_foot():
    st.sidebar.markdown(
        '<div class="bs-sidebar-card"><strong>NHANES 2011-2012</strong>'
        'Educational exploration only. Not intended for clinical diagnosis or causal conclusions.</div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def load_default():
    return pd.read_csv(DATA_PATH)


def prepare_upload(file):
    data = pd.read_csv(file)
    if "SEQN" in data.columns:
        data_validator.validate_columns(data, list(COLUMN_MAPPING))
        data = data_cleaner.clean_dataset(data[list(COLUMN_MAPPING)])
    data_validator.validate_columns(data, REQUIRED)
    if data.empty:
        raise ValueError("No eligible records in this file.")
    return data


def upload_page(data):
    _topbar("Data Upload and Quality", "CSV Validation")
    _hero_card(
        "Dataset Ingestion",
        "Manage Your Active Cohort",
        "Upload a cleaned CSV or merged NHANES file that requires cleaning, review missingness, or restore the default dataset.",
        "Ready for CSV",
    )
    file = st.file_uploader("Upload a cleaned or merged NHANES CSV", type="csv")
    btn_left, btn_right, _ = st.columns([1.2, 1.4, 2.4])
    with btn_left:
        if file and st.button("Use this file", type="primary", use_container_width=True):
            try:
                st.session_state.data = prepare_upload(file)
                st.rerun()
            except (DataToolkitError, ValueError, KeyError) as error:
                st.error(f"Could not use this file: {error}")
    with btn_right:
        if st.button("Load the default dataset", use_container_width=True):
            st.session_state.pop("data", None)
            st.rerun()

    _section_label("Quality Summary", "Active dataset")
    for column, (label, value, detail, icon, tone) in zip(
        st.columns(3),
        [
            ("Records", len(data), "Eligible participant rows", "db", "mint"),
            ("Missing values", int(data.isna().sum().sum()), "Empty cells across columns", "alert", "sky"),
            ("Duplicate rows", int(data.duplicated().sum()), "Exact duplicate records", "copy", "ice"),
        ],
    ):
        with column:
            _clay_kpi(label, f"{value:,}", detail, icon=icon, tone=tone)

    left_tbl, right_tbl = st.columns([1, 2.1], gap="medium")
    with left_tbl:
        _section_label("Missing values by column")
        st.dataframe(data.isna().sum().rename("missing"), use_container_width=True)
    with right_tbl:
        _section_label("Preview", "First 10 rows")
        st.dataframe(data.head(10), use_container_width=True)

    with st.expander("Enter records manually (stored for this session only)"):
        render_entry()


def filter_data(data):
    st.sidebar.header("Filters")
    low, high = int(data["age"].min()), int(data["age"].max())
    ages = st.sidebar.slider("Age range", low, high, (low, high))
    groups = st.sidebar.multiselect("Smoking group", GROUPS, default=GROUPS)
    sex = st.sidebar.selectbox("Sex", ["All", *SEX], format_func=lambda x: SEX.get(x, x))
    race = st.sidebar.selectbox(
        "Race / Ethnicity",
        ["All", *RACE_ETHNICITY],
        format_func=lambda x: RACE_ETHNICITY.get(x, x),
    )
    result = data[data["age"].between(*ages) & data["smoking_group"].isin(groups)]
    if sex != "All":
        result = result[result["sex"] == sex]
    if race != "All":
        result = result[result["race_ethnicity"] == race]
    return result


def overview_page(data):
    _topbar("Dashboard", "NHANES 2011-2012")
    _hero_card(
        "Smoking History & Spirometry",
        "BreatheScope: Lung-Function Analytics",
        "Interactive exploration of FEV1 and FEV1/FVC across never, former, and current smoking groups.",
        f"{len(data):,} Participants" if not data.empty else "No Matches",
    )
    st.info("Educational exploration of NHANES 2011-2012. Not for diagnosis or causal conclusions.")
    if data.empty:
        _empty_card("No matching participants", "Widen the age range, smoking group, sex, or race/ethnicity filters in the sidebar.")
        st.warning("No participants match the filters.")
        return

    _section_label("Cohort Snapshot", "Filtered sample")
    first, second, third = st.columns(3, gap="medium")
    with first:
        _clay_kpi("Participants", f"{len(data):,}", "Matching active filters", icon="users", tone="mint")
    with second:
        _clay_kpi("Mean FEV1", f"{data['fev1'].mean():,.0f} mL", "Forced expiratory volume", icon="lungs", tone="sky")
    with third:
        _clay_kpi("Mean FEV1/FVC", f"{(data['fev1'] / data['fvc']).mean():.3f}", "Spirometry ratio", icon="activity", tone="ice")

    _group_legend()
    _section_label("Participant Preview", "First 10 rows")
    st.dataframe(data.head(10), use_container_width=True)


def show(fig, ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend = ax.legend()
    if legend is not None:
        legend.get_frame().set_linewidth(0.8)
    fig.tight_layout(pad=1.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def charts_page(data):
    _topbar("Smoking-Group Exploration", "Spirometry Charts")
    _group_legend()
    outliers = st.checkbox("Show outliers on box plot", value=True)
    groups = {name: data[data["smoking_group"] == name] for name in GROUPS}
    groups = {name: rows for name, rows in groups.items() if len(rows)}
    if not groups:
        _empty_card("No participants to plot", "Adjust the sidebar filters so at least one smoking group contains matching records.")
        st.warning("No participants match the filters.")
        return

    colors = GROUP_COLORS
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.bar(name, len(rows), color=colors[name], edgecolor=NAVY_INK, linewidth=0.7, width=0.56, label=name)
            ax.grid(axis="x", visible=False)
            show(fig, ax, "Participants by smoking group", "Smoking group", "Participants")

        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            boxes = ax.boxplot(
                [rows["fev1"] for rows in groups.values()],
                showfliers=outliers,
                patch_artist=True,
                widths=0.52,
                medianprops={"color": NAVY_INK, "linewidth": 1.9},
                whiskerprops={"color": SLATE_TEXT, "linewidth": 1.2},
                capprops={"color": SLATE_TEXT, "linewidth": 1.2},
                flierprops={"marker": "o", "markersize": 3.4, "markerfacecolor": "#607A82", "markeredgecolor": "none", "alpha": 0.45},
            )
            for name, box in zip(groups, boxes["boxes"]):
                box.set_facecolor(colors[name])
                box.set_edgecolor(NAVY_INK)
                box.set_linewidth(0.85)
                box.set_alpha(0.92)
                box.set_label(name)
            ax.set_xticks(range(1, len(groups) + 1), list(groups))
            ax.grid(axis="x", visible=False)
            show(fig, ax, "FEV1 by smoking group", "Smoking group", "FEV1 (mL)")

    with right:
        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            ax.hist(
                [rows["fev1"] for rows in groups.values()],
                bins=30,
                stacked=True,
                label=list(groups),
                color=[colors[name] for name in groups],
                edgecolor=SLATE_CARD,
                linewidth=0.4,
            )
            ax.grid(axis="x", visible=False)
            show(fig, ax, "FEV1 distribution", "FEV1 (mL)", "Participants")

        with st.container():
            st.markdown('<span class="bs-clay-marker"></span>', unsafe_allow_html=True)
            fig, ax = plt.subplots()
            for name, rows in groups.items():
                ax.scatter(rows["age"], rows["fev1"], s=15, alpha=0.62, color=colors[name], edgecolors="none", label=name)
            show(fig, ax, "Age vs FEV1", "Age (years)", "FEV1 (mL)")

    results = LungAnalyzer().analyze(pd.concat(groups.values()))
    _section_label("Statistical Tables", "LungAnalyzer")
    st.subheader("Descriptive statistics")
    st.dataframe(results["statistics"].round(1), use_container_width=True)
    corr_col, out_col = st.columns(2, gap="medium")
    with corr_col:
        st.subheader("Correlation")
        st.dataframe(results["correlation"].round(2), use_container_width=True)
    with out_col:
        st.subheader("Outliers (1.5 x IQR rule)")
        st.dataframe(results["outliers"], use_container_width=True)


def downloads_page(data):
    _topbar("Downloads", "Export Center")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(
            f'<div class="bs-dl-card"><div class="bs-dl-tag">Dataset Export · CSV</div>'
            f'<div class="bs-dl-title">Filtered cleaned data</div>'
            f'<p class="bs-dl-desc">Contains {len(data):,} participant rows matching your active sidebar filters.</p></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download filtered cleaned data (CSV)",
            data.to_csv(index=False),
            "breathescope_cleaned_data.csv",
            "text/csv",
            use_container_width=True,
        )
    model = load_model()
    with right:
        if model is not None:
            st.markdown(
                '<div class="bs-dl-card"><div class="bs-dl-tag">Metrics Export · JSON</div>'
                '<div class="bs-dl-title">Evaluation summary</div>'
                '<p class="bs-dl-desc">Filtered record count paired with the trained model metrics table.</p></div>',
                unsafe_allow_html=True,
            )
            summary = {
                "filtered_records": len(data),
                "model_metrics": model.metrics.to_dict(orient="index"),
            }
            st.download_button(
                "Download evaluation summary (JSON)",
                json.dumps(summary, indent=4),
                "breathescope_summary.json",
                "application/json",
                use_container_width=True,
            )
        else:
            _empty_card("Model summary unavailable", "Load or train the evaluation model to enable JSON summary export.")


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    using_custom = st.session_state.get("data") is not None
    _render_sidebar_brand(using_custom)
    page = st.sidebar.radio(
        "Page",
        [
            "Overview",
            "Data Upload and Quality",
            "Smoking-Group Exploration",
            "Model Results",
            "Prediction",
            "Downloads",
        ],
    )
    if page == "Model Results":
        _render_sidebar_foot()
        _topbar("Model Results", "Evaluation")
        render_model_results()
        return
    if page == "Prediction":
        _render_sidebar_foot()
        _topbar("Prediction", "FEV1 Estimator")
        render_prediction_form()
        return

    try:
        data = st.session_state.get("data")
        data = load_default() if data is None else data
    except FileNotFoundError:
        _render_sidebar_foot()
        st.error(f"Default dataset not found: {DATA_PATH}")
        return

    if page == "Data Upload and Quality":
        _render_sidebar_foot()
        upload_page(data)
        return

    filtered = filter_data(data)
    _render_sidebar_foot()
    if page == "Overview":
        overview_page(filtered)
    elif page == "Smoking-Group Exploration":
        charts_page(filtered)
    else:
        downloads_page(filtered)


if __name__ == "__main__":
    main()
