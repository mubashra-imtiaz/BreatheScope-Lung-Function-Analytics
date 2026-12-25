"""Visual styling only: page CSS and chart appearance."""
from urllib.parse import quote

import matplotlib.pyplot as plt
import streamlit as st

GROUP_COLORS = ["#0B7A75", "#E3A32F", "#C8475D"]

# A spirometry flow-volume loop, drawn behind every page title
CURVE = quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 120" fill="none" '
    'stroke="#7FE0D4" stroke-width="3" stroke-linecap="round">'
    '<path d="M20 62 C40 5 60 8 85 20 S200 52 280 62"/>'
    '<path d="M280 62 C240 112 80 118 20 62" opacity=".45"/></svg>')

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lexend:wght@500;600&display=swap');

h1, h2, h3 { font-family: 'Lexend', sans-serif !important; letter-spacing: -0.01em; }

.stMain h1 {
    color: #FFFFFF !important;
    background: url("data:image/svg+xml,CURVE") right 1rem center / auto 90% no-repeat,
                #0E3A47;
    border-radius: 16px;
    padding: 2rem 11rem 2rem 1.75rem !important;
    font-size: 1.9rem !important;
    margin-bottom: 1rem;
}
.stMain h1 a { display: none; }
.stMain h2, .stMain h3 { color: #0E3A47; }

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #D5E5E6;
    border-left: 5px solid #0B7A75;
    border-radius: 12px;
    padding: 1rem 1.25rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    width: 100%;
    padding: 0.45rem 0.6rem;
    border-radius: 8px;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #17505F;
}

[data-testid="stForm"], [data-testid="stExpander"] details,
[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF;
    border-radius: 12px;
}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {
    border: 1.5px solid #0B7A75;
    font-weight: 600;
}

@media (max-width: 640px) {
    .stMain h1 { background: #0E3A47; padding: 1.25rem !important; }
}
</style>
""".replace("CURVE", CURVE)


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)
    plt.rcParams.update({
        "axes.prop_cycle": plt.cycler(color=GROUP_COLORS),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9DB8BB",
        "axes.titleweight": "bold",
        "axes.titlecolor": "#0E3A47",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E3EDEE",
        "legend.frameon": False,
    })
