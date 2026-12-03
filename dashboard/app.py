"""
Dashboard Module
------------------
Streamlit-based interface for classifying network traffic samples.

- Automatically selects and loads the best-performing model for the chosen
  dataset (by macro-F1 score from src/evaluate.py's saved comparison
  report) — no manual model picking.
- Two ways to provide traffic data for classification:
    1. Upload a CSV of raw traffic records
    2. Enter a single record's values manually (a real analyst use case:
       checking one suspicious connection by hand)
- Shows the predicted class, confidence, and a SHAP explanation of which
  features drove the prediction (tree models only — see note below).

Usage:
    streamlit run dashboard/app.py
"""

import os
import sys
import joblib
import altair as alt
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.preprocessing import transform_raw_dataframe
from src.explainability import per_class_shap_list

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")

# ----------------------------------------------------------------------------
# Theme (light)
# ----------------------------------------------------------------------------
BG = "#f4f6fb"
SURFACE = "#ffffff"
SURFACE_2 = "#f1f4fa"
BORDER = "#e1e7f0"
TEXT = "#0f172a"
MUTED = "#64748b"
INDIGO = "#4f46e5"
TEAL = "#0891b2"
GREEN = "#059669"
RED = "#e11d48"

st.set_page_config(
    page_title="AI-Powered NIDS Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
    .stApp {{
        background:
            radial-gradient(900px 480px at 8% -10%, rgba(79,70,229,0.10), transparent 60%),
            radial-gradient(800px 480px at 100% 0%, rgba(8,145,178,0.10), transparent 60%),
            {BG};
        color: {TEXT};
    }}
    /* Keep text readable even if the viewer's browser is in dark mode */
    .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
    .stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stCaptionContainer"] {{ color: {TEXT}; }}
    .stApp [data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
    #MainMenu, footer {{ visibility: hidden; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }}

    /* ---- Hero ---- */
    .hero {{
        position: relative; overflow: hidden;
        padding: 2.2rem 2.4rem; border-radius: 22px; margin-bottom: 1.6rem;
        background: linear-gradient(120deg, {INDIGO} 0%, #6366f1 45%, {TEAL} 100%);
        box-shadow: 0 18px 40px -18px rgba(79,70,229,0.55);
    }}
    .hero::before {{
        content: ""; position: absolute; right: -80px; top: -80px; width: 320px; height: 320px;
        border-radius: 50%; background: rgba(255,255,255,0.12);
    }}
    .hero::after {{
        content: ""; position: absolute; right: 120px; bottom: -120px; width: 260px; height: 260px;
        border-radius: 50%; background: rgba(255,255,255,0.08);
    }}
    .hero-inner {{ position: relative; z-index: 1; }}
    .hero-badge {{
        display: inline-flex; align-items: center; gap: .5rem;
        font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
        color: #ffffff; background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.35);
        padding: .3rem .8rem; border-radius: 999px; margin-bottom: .9rem;
    }}
    .pulse {{
        width: 8px; height: 8px; border-radius: 50%; background: #6ee7b7;
        animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(110,231,183,.7); }}
        70% {{ box-shadow: 0 0 0 10px rgba(110,231,183,0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(110,231,183,0); }}
    }}
    .stApp .hero h1 {{
        font-size: 2.3rem; font-weight: 800; line-height: 1.15; margin: 0 0 .5rem 0; padding: 0;
        color: #ffffff;
    }}
    .stApp .hero p {{ color: rgba(255,255,255,0.88); font-size: 1.02rem; margin: 0; max-width: 700px; }}

    /* ---- Section headings ---- */
    .section {{ display: flex; align-items: center; gap: .75rem; margin: 2.2rem 0 1rem 0; }}
    .section .num {{
        width: 32px; height: 32px; border-radius: 10px; display: grid; place-items: center;
        font-weight: 700; font-size: .9rem; color: #ffffff;
        background: linear-gradient(135deg, {INDIGO}, {TEAL});
        box-shadow: 0 6px 14px -6px rgba(79,70,229,.6);
    }}
    .section .title {{ font-size: 1.3rem; font-weight: 700; color: {TEXT}; }}
    .section .sub {{ color: {MUTED}; font-size: .9rem; margin-left: auto; }}

    /* ---- Cards ---- */
    .card {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 16px;
        padding: 1.2rem 1.4rem; height: 100%;
        box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -14px rgba(15,23,42,.12);
    }}
    .card-title {{
        font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
        color: {MUTED}; font-weight: 700; margin-bottom: .5rem;
    }}
    .card-value {{ font-size: 1.8rem; font-weight: 800; color: {TEXT}; line-height: 1.1; }}
    .card-note {{ color: {MUTED}; font-size: .85rem; margin-top: .35rem; }}

    /* ---- Verdict banner ---- */
    .verdict {{
        border-radius: 18px; padding: 1.5rem 1.8rem; display: flex; align-items: center; gap: 1.2rem;
        border: 1px solid; margin-bottom: 1rem;
    }}
    .verdict.safe {{
        background: linear-gradient(135deg, #ecfdf5, #ffffff);
        border-color: #a7f3d0;
        box-shadow: 0 12px 30px -18px rgba(5,150,105,.5);
    }}
    .verdict.threat {{
        background: linear-gradient(135deg, #fff1f2, #ffffff);
        border-color: #fecdd3;
        box-shadow: 0 12px 30px -18px rgba(225,29,72,.55);
    }}
    .verdict .icon {{ font-size: 2.6rem; }}
    .verdict .label {{ font-size: .75rem; letter-spacing: .14em; text-transform: uppercase; font-weight: 800; }}
    .verdict.safe .label {{ color: {GREEN}; }}
    .verdict.threat .label {{ color: {RED}; }}
    .verdict .name {{ font-size: 2rem; font-weight: 800; color: {TEXT}; line-height: 1.15; }}
    .verdict .conf {{ margin-left: auto; text-align: right; }}
    .verdict .conf .big {{ font-size: 2.2rem; font-weight: 800; color: {TEXT}; }}
    .verdict .conf .small {{ color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .1em; }}

    /* ---- Confidence meter ---- */
    .meter {{ height: 8px; border-radius: 999px; background: {SURFACE_2}; overflow: hidden; margin-top: .6rem; }}
    .meter > div {{ height: 100%; border-radius: 999px; }}

    /* ---- Pills ---- */
    .pill {{
        display: inline-block; font-size: .72rem; font-weight: 600; padding: .22rem .65rem;
        border-radius: 999px; border: 1px solid {BORDER}; color: {MUTED}; background: {SURFACE_2};
        margin-right: .35rem;
    }}
    .pill.indigo {{ color: {INDIGO}; border-color: #c7d2fe; background: #eef2ff; }}
    .pill.red {{ color: {RED}; border-color: #fecdd3; background: #fff1f2; }}

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {{
        background: {SURFACE}; border-right: 1px solid {BORDER};
    }}
    .brand {{ display: flex; align-items: center; gap: .7rem; margin-bottom: 1.2rem; }}
    .brand .logo {{
        width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; font-size: 1.4rem;
        background: linear-gradient(135deg, {INDIGO}, {TEAL});
        box-shadow: 0 8px 16px -8px rgba(79,70,229,.7);
    }}
    .brand .t1 {{ font-weight: 800; font-size: 1.05rem; color: {TEXT}; line-height: 1.1; }}
    .brand .t2 {{ color: {MUTED}; font-size: .75rem; }}
    .side-label {{
        font-size: .7rem; letter-spacing: .12em; text-transform: uppercase; color: {MUTED};
        font-weight: 700; margin: 1.1rem 0 .4rem 0;
    }}
    .model-box {{
        border: 1px solid #c7d2fe; border-radius: 14px; padding: 1rem;
        background: linear-gradient(160deg, #eef2ff, #ecfeff);
    }}
    .model-box .name {{ font-size: 1.15rem; font-weight: 800; color: {TEXT}; }}
    .model-box .row {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: .85rem; margin-top: .45rem; }}
    .model-box .row b {{ color: {TEXT}; font-family: 'JetBrains Mono', monospace; }}

    /* ---- Native widgets ---- */
    div[data-testid="stForm"] {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 16px; padding: 1.2rem 1.4rem;
        box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -14px rgba(15,23,42,.12);
    }}
    .stApp input, .stApp textarea, .stApp [data-baseweb="select"] > div,
    .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"] {{
        background-color: {SURFACE} !important; color: {TEXT} !important;
        border-color: {BORDER} !important;
    }}
    .stApp [data-baseweb="select"] * {{ color: {TEXT} !important; }}
    .stButton > button, .stDownloadButton > button {{
        border-radius: 12px; font-weight: 600; border: 1px solid {BORDER};
        background: {SURFACE}; color: {TEXT}; transition: all .2s ease;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: {INDIGO}; color: {INDIGO}; transform: translateY(-1px);
        box-shadow: 0 8px 20px -10px rgba(79,70,229,.45);
    }}
    div[data-testid="stFormSubmitButton"] > button {{
        border-radius: 12px; font-weight: 700; border: none; color: #ffffff;
        background: linear-gradient(135deg, {INDIGO}, {TEAL});
        box-shadow: 0 10px 22px -10px rgba(79,70,229,.7); transition: all .2s ease;
    }}
    div[data-testid="stFormSubmitButton"] > button:hover {{
        color: #ffffff; filter: brightness(1.07); transform: translateY(-1px);
    }}
    div[data-testid="stFileUploader"] section {{
        background: {SURFACE}; border: 1.5px dashed #c3cde0; border-radius: 16px;
    }}
    div[data-testid="stFileUploader"] section:hover {{ border-color: {INDIGO}; background: #f8f9ff; }}
    div[data-testid="stFileUploader"] section * {{ color: {TEXT}; }}
    /* Expanders: force light header + body */
    div[data-testid="stExpander"], div[data-testid="stExpander"] details {{
        border: 1px solid {BORDER} !important; border-radius: 12px !important;
        background: {SURFACE} !important;
    }}
    div[data-testid="stExpander"] summary {{
        background: {SURFACE} !important; border-radius: 12px;
    }}
    div[data-testid="stExpander"] summary:hover {{ background: {SURFACE_2} !important; }}
    div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * {{
        color: {TEXT} !important; fill: {TEXT} !important;
    }}

    /* Uploaded-file chip */
    div[data-testid="stFileUploaderFile"], div[data-testid="stFileUploaderFile"] > div {{
        background: {SURFACE_2} !important; border-radius: 12px;
    }}
    div[data-testid="stFileUploaderFile"] *, div[data-testid="stFileUploaderFileName"] {{
        color: {TEXT} !important;
    }}
    div[data-testid="stFileUploaderFile"] small {{ color: {MUTED} !important; }}
    div[data-testid="stFileUploaderFileData"] svg, div[data-testid="stFileUploaderDeleteBtn"] svg {{
        color: {INDIGO} !important; fill: {INDIGO} !important;
    }}
    div[data-testid="stFileUploaderDropzoneInstructions"] * {{ color: {MUTED} !important; }}
    div[data-testid="stFileUploader"] button {{
        background: {SURFACE} !important; color: {TEXT} !important; border: 1px solid {BORDER} !important;
    }}

    /* Broad override: nothing inside the dropzone may keep a dark fill,
       whatever Streamlit version / internal element names are in use */
    div[data-testid="stFileUploader"] section *:not(button):not(svg):not(path):not(rect) {{
        background-color: transparent !important; color: {TEXT} !important;
    }}
    div[data-testid="stFileUploader"] section small,
    div[data-testid="stFileUploader"] section [data-testid="stFileUploaderDropzoneInstructions"] * {{
        color: {MUTED} !important;
    }}
    div[data-testid="stFileUploader"] div[data-testid="stFileUploaderFile"] {{
        background-color: {SURFACE_2} !important; border: 1px solid {BORDER}; border-radius: 12px;
    }}
    div[data-testid="stFileUploader"] section button {{
        background-color: {SURFACE} !important; color: {TEXT} !important;
        border: 1px solid {BORDER} !important;
    }}
    div[data-testid="stFileUploader"] section button svg {{ color: {TEXT} !important; fill: {TEXT} !important; }}

    /* Streamlit's own alert boxes (info / warning / error / success) */
    div[data-testid="stAlert"], div[data-testid="stAlertContainer"],
    div[data-testid="stNotification"] {{
        background-color: #eef2ff !important; border: 1px solid #c7d2fe !important;
        border-radius: 12px !important;
    }}
    div[data-testid="stAlert"] *, div[data-testid="stAlertContainer"] *,
    div[data-testid="stNotification"] * {{
        background-color: transparent !important; color: {TEXT} !important;
    }}

    /* Callout boxes drawn by the app itself */
    .callout {{
        display: flex; gap: .8rem; align-items: flex-start; padding: 1rem 1.2rem;
        border-radius: 14px; border: 1px solid #c7d2fe; background: #eef2ff; margin: .6rem 0;
    }}
    .callout .ic {{ font-size: 1.2rem; line-height: 1.4; }}
    .callout .tx {{ color: {TEXT}; font-size: .95rem; line-height: 1.5; }}
    .callout.error {{ background: #fff1f2; border-color: #fecdd3; }}

    /* Dropdown menus, number-input steppers, code blocks, alerts */
    [data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="menu"] {{ background: {SURFACE} !important; }}
    [data-baseweb="popover"] li, [data-baseweb="popover"] li * {{ color: {TEXT} !important; }}
    [data-baseweb="popover"] li:hover {{ background: {SURFACE_2} !important; }}
    .stApp [data-testid="stNumberInput"] button {{
        background: {SURFACE_2} !important; color: {TEXT} !important; border-color: {BORDER} !important;
    }}
    .stApp pre, .stApp [data-testid="stCode"] pre, .stApp [data-testid="stCodeBlock"] pre {{
        background: {SURFACE_2} !important; border: 1px solid {BORDER}; border-radius: 12px;
    }}
    .stApp pre code, .stApp pre code span {{ color: {TEXT} !important; }}
    .stApp [data-testid="stAlert"] * {{ color: {TEXT}; }}
    .stApp [data-testid="stRadio"] label p {{ color: {TEXT} !important; }}

    /* Custom HTML tables (replace dark canvas dataframes) */
    .tbl-wrap {{
        overflow-x: auto; border: 1px solid {BORDER}; border-radius: 12px; background: {SURFACE};
    }}
    table.nids-table {{ border-collapse: collapse; width: 100%; font-size: .85rem; }}
    table.nids-table th {{
        background: {SURFACE_2}; color: {MUTED}; text-align: right; font-weight: 700;
        font-size: .72rem; letter-spacing: .06em; text-transform: uppercase;
        padding: .6rem .8rem; border-bottom: 1px solid {BORDER}; white-space: nowrap;
    }}
    table.nids-table th:first-child {{ text-align: left; }}
    table.nids-table td {{
        padding: .55rem .8rem; color: {TEXT}; text-align: right; white-space: nowrap;
        border-bottom: 1px solid {BORDER}; font-family: 'JetBrains Mono', monospace;
    }}
    table.nids-table td:first-child, table.nids-table tbody th {{
        text-align: left; font-family: 'Inter', sans-serif; font-weight: 600; color: {TEXT};
        background: {SURFACE}; text-transform: none; letter-spacing: 0; font-size: .85rem;
    }}
    table.nids-table tbody tr:last-child td, table.nids-table tbody tr:last-child th {{ border-bottom: none; }}
    table.nids-table tbody tr:hover td, table.nids-table tbody tr:hover th {{ background: #f8f9ff; }}
    code {{ font-family: 'JetBrains Mono', monospace !important; }}
    hr {{ border-color: {BORDER}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def section_header(num, title, sub=""):
    st.markdown(
        f'<div class="section"><div class="num">{num}</div>'
        f'<div class="title">{title}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def html_table(df, index=True):
    """Light-themed table. Streamlit's st.dataframe draws on a canvas that
    follows the viewer's own dark/light setting, so we render HTML instead."""
    html = df.rename_axis(None).to_html(
        classes="nids-table", border=0, index=index,
        float_format=lambda x: f"{x:.4f}", escape=True,
    )
    st.markdown(f'<div class="tbl-wrap">{html}</div>', unsafe_allow_html=True)


def callout(text, kind="info"):
    """Light-themed message box (st.info/st.error follow the viewer's dark mode)."""
    icon = "⚠️" if kind == "error" else "ℹ️"
    st.markdown(
        f'<div class="callout {kind}"><div class="ic">{icon}</div>'
        f'<div class="tx">{text}</div></div>',
        unsafe_allow_html=True,
    )


def is_benign(label):
    return str(label).strip().lower() in {"normal", "benign", "0"}


DATASET_LABELS = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15"}

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero"><div class="hero-inner">
        <div class="hero-badge"><span class="pulse"></span>Live Analysis Engine</div>
        <h1>AI-Powered Network Intrusion Detection</h1>
        <p>Classify network traffic in seconds, see how confident the model is, and
        understand exactly which features drove the decision with SHAP explanations.</p>
    </div></div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: dataset selection only — model is chosen automatically ---
st.sidebar.markdown(
    '<div class="brand"><div class="logo">🛡️</div><div>'
    '<div class="t1">NIDS Console</div><div class="t2">Threat classification</div>'
    "</div></div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="side-label">Dataset</div>', unsafe_allow_html=True)
dataset = st.sidebar.selectbox(
    "Dataset",
    ["nslkdd", "unsw"],
    format_func=lambda d: DATASET_LABELS.get(d, d),
    label_visibility="collapsed",
)


@st.cache_resource
def load_artifacts(dataset):
    return joblib.load(os.path.join(PROCESSED_DIR, f"{dataset}_artifacts.pkl"))


@st.cache_data
def get_best_model_name(dataset):
    """Reads src/evaluate.py's saved comparison report and returns the
    model with the highest macro-F1 score — this is what makes model
    selection automatic instead of a manual dropdown."""
    report_path = os.path.join(REPORTS_DIR, f"{dataset}_model_comparison.csv")
    if not os.path.exists(report_path):
        return None, None
    df = pd.read_csv(report_path).sort_values("f1_macro", ascending=False)
    best = df.iloc[0]
    return best["model"], df


@st.cache_resource
def load_model(dataset, model_name):
    if model_name == "neural_net":
        from tensorflow import keras
        path = os.path.join(MODELS_DIR, f"{dataset}_neural_net.keras")
        return keras.models.load_model(path)
    path = os.path.join(MODELS_DIR, f"{dataset}_{model_name}.pkl")
    return joblib.load(path)


def predict_proba(model, model_name, X):
    """Unifies prediction across sklearn/XGBoost models (.predict_proba)
    and the Keras neural net (.predict returns softmax probabilities
    directly, with no separate predict_proba method)."""
    if model_name == "neural_net":
        return model.predict(X, verbose=0)
    return model.predict_proba(X)


try:
    artifacts = load_artifacts(dataset)
    best_model_name, comparison_df = get_best_model_name(dataset)
    class_names = artifacts["target_encoder"].classes_
    cat_cols = artifacts["cat_cols"]
    num_cols = artifacts["num_cols"]
    feature_columns = artifacts["feature_columns"]
    encoders = artifacts["encoders"]
    scaler = artifacts["scaler"]
except FileNotFoundError:
    st.warning(
        f"Processed data not found for '{dataset}'. Run:\n\n"
        f"```\npython src/preprocessing.py --dataset {dataset}\n```"
    )
    st.stop()

if best_model_name is None:
    st.warning(
        "No evaluation report found yet, so the best model can't be "
        f"determined automatically. Run:\n\n"
        f"```\npython src/train_models.py --dataset {dataset}\n"
        f"python src/evaluate.py --dataset {dataset}\n```"
    )
    st.stop()

model = load_model(dataset, best_model_name)

best_row = comparison_df.iloc[0]
st.sidebar.markdown('<div class="side-label">Auto-selected model</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    f"""
    <div class="model-box">
        <div class="name">{best_model_name}</div>
        <div class="row"><span>F1 (macro)</span><b>{best_row['f1_macro']:.3f}</b></div>
        <div class="row"><span>Accuracy</span><b>{best_row['accuracy']:.3f}</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="side-label">Benchmarks</div>', unsafe_allow_html=True)
with st.sidebar.expander("Full model comparison"):
    html_table(comparison_df.set_index("model"))

# --- Top KPI strip ---
k1, k2, k3, k4 = st.columns(4)
kpis = [
    ("Dataset", DATASET_LABELS.get(dataset, dataset), "Active training schema"),
    ("Best Model", best_model_name, "Highest macro-F1"),
    ("Classes", str(len(class_names)), "Traffic categories"),
    ("Features", str(len(feature_columns)), "Raw input columns"),
]
for col, (title, value, note) in zip((k1, k2, k3, k4), kpis):
    col.markdown(
        f'<div class="card"><div class="card-title">{title}</div>'
        f'<div class="card-value">{value}</div>'
        f'<div class="card-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

# --- Input mode ---
section_header(1, "Provide a traffic record", "Upload or enter manually")
input_mode = st.radio(
    "Input method",
    ["Upload CSV", "Enter values manually"],
    horizontal=True,
    label_visibility="collapsed",
)

raw_record = None  # single-row raw DataFrame, before encoding/scaling

if input_mode == "Upload CSV":
    st.caption(
        f"CSV must contain these {len(feature_columns)} raw columns "
        "(unscaled numbers, original category names — same schema as the "
        "raw dataset, no label column):"
    )
    with st.expander("Show required columns"):
        st.code(", ".join(feature_columns), language=None)

    template = pd.DataFrame([{
        **{c: [v for v in encoders[c].classes_ if v != "__unseen__"][0]
           for c in cat_cols},
        **{c: float(scaler.mean_[num_cols.index(c)]) for c in num_cols},
    }])[feature_columns]
    st.download_button(
        "⬇  Download CSV template (with example values)",
        template.to_csv(index=False),
        file_name=f"{dataset}_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV", type="csv")
    if uploaded is not None:
        uploaded_df = pd.read_csv(uploaded)
        missing = [c for c in feature_columns if c not in uploaded_df.columns]
        if missing:
            callout(f"Uploaded CSV is missing required columns: {missing}", "error")
            st.stop()
        row_idx = 0
        if len(uploaded_df) > 1:
            row_idx = st.number_input(
                "Row to classify", 0, len(uploaded_df) - 1, 0
            )
        raw_record = uploaded_df.iloc[[row_idx]][feature_columns]

else:  # Enter values manually
    st.caption(
        "Enter a single traffic record's raw values. Numeric fields default "
        "to the training-set average; categorical fields default to a "
        "common value — adjust whatever you actually want to test."
    )
    with st.form("manual_entry_form"):
        values = {}
        col_a, col_b = st.columns(2)
        for i, col in enumerate(feature_columns):
            target_col = col_a if i % 2 == 0 else col_b
            if col in cat_cols:
                options = [c for c in encoders[col].classes_ if c != "__unseen__"]
                values[col] = target_col.selectbox(col, options)
            else:
                default_val = float(scaler.mean_[num_cols.index(col)])
                values[col] = target_col.number_input(
                    col, value=round(default_val, 4)
                )
        submitted = st.form_submit_button("🔍  Classify this record")
    if submitted:
        raw_record = pd.DataFrame([values])[feature_columns]

if raw_record is None:
    callout("Upload a CSV or submit the manual entry form above to classify a record.")
    st.stop()

with st.expander("Raw input record", expanded=False):
    html_table(raw_record, index=False)

# --- Transform using the SAME pipeline the model was trained on ---
processed_record = transform_raw_dataframe(raw_record, dataset)

# --- Prediction ---
section_header(2, "Prediction", f"Model: {best_model_name}")
proba = predict_proba(model, best_model_name, processed_record)[0]
pred_idx = int(np.argmax(proba))
pred_label = class_names[pred_idx]
confidence = float(proba[pred_idx])

benign = is_benign(pred_label)
verdict_cls = "safe" if benign else "threat"
verdict_icon = "✅" if benign else "🚨"
verdict_text = "Normal traffic" if benign else "Threat detected"
st.markdown(
    f"""
    <div class="verdict {verdict_cls}">
        <div class="icon">{verdict_icon}</div>
        <div>
            <div class="label">{verdict_text}</div>
            <div class="name">{pred_label}</div>
        </div>
        <div class="conf">
            <div class="big">{confidence * 100:.1f}%</div>
            <div class="small">Confidence</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1, 2])
with col1:
    meter_color = GREEN if benign else RED
    runner_up = np.argsort(proba)[::-1][1] if len(proba) > 1 else None
    runner_html = ""
    if runner_up is not None:
        runner_html = (
            f'<div class="card-note">Runner-up: <b>{class_names[runner_up]}</b> '
            f'({proba[runner_up] * 100:.1f}%)</div>'
        )
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Model certainty</div>
            <div class="card-value">{confidence * 100:.1f}%</div>
            <div class="meter"><div style="width:{confidence * 100:.1f}%;background:{meter_color}"></div></div>
            <div style="height:.9rem"></div>
            <span class="pill indigo">{best_model_name}</span>
            <span class="pill">{DATASET_LABELS.get(dataset, dataset)}</span>
            <div style="height:.6rem"></div>
            {runner_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    proba_df = pd.DataFrame({"class": class_names, "probability": proba}).sort_values(
        "probability", ascending=False
    )
    proba_df["predicted"] = proba_df["class"] == pred_label
    chart = (
        alt.Chart(proba_df)
        .mark_bar(cornerRadiusEnd=6, height=22)
        .encode(
            x=alt.X(
                "probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title=None, grid=True, gridColor=BORDER,
                              labelColor=MUTED, domainColor=BORDER),
            ),
            y=alt.Y("class:N", sort="-x", title=None,
                    axis=alt.Axis(labelColor=TEXT, labelFontSize=12, domain=False, ticks=False)),
            color=alt.condition(
                alt.datum.predicted,
                alt.value(RED if not benign else GREEN),
                alt.value("#a5b4fc"),
            ),
            tooltip=[alt.Tooltip("class:N"), alt.Tooltip("probability:Q", format=".2%")],
        )
        .properties(width="container", height=max(160, 34 * len(proba_df)),
                    title=alt.TitleParams("Class probabilities", color=MUTED,
                                          fontSize=12, anchor="start"))
        .configure(background=SURFACE)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart)

# --- Explainability ---
section_header(3, "Why did the model predict this?", "SHAP feature attribution")
if best_model_name == "neural_net":
    callout(
        "SHAP explanation is only available for the tree-based models "
        "(Random Forest / XGBoost) via the fast TreeExplainer used in this "
        "project. The auto-selected best model is the neural network, so "
        "no explanation is shown here — this is expected, not an error."
    )
else:
    with st.spinner("Computing SHAP explanation..."):
        explainer = shap.TreeExplainer(model)
        raw_shap_values = explainer.shap_values(processed_record)
        shap_list = per_class_shap_list(
            raw_shap_values, n_features=processed_record.shape[1]
        )
        class_shap = shap_list[pred_idx][0]
        contributions = (
            pd.Series(class_shap, index=processed_record.columns)
            .sort_values(key=abs, ascending=False)
            .head(10)
        )

    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    colors = [RED if v > 0 else INDIGO for v in contributions.values]
    ax.barh(contributions.index[::-1], contributions.values[::-1],
            color=colors[::-1], height=0.62)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on prediction)", color=MUTED, fontsize=9)
    ax.set_title(f"Top features driving '{pred_label}' classification",
                 color=TEXT, fontsize=11, fontweight="bold", loc="left", pad=12)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="x", color=BORDER, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        '<span class="pill red">● Pushes toward predicted class</span>'
        '<span class="pill indigo">● Pushes away from it</span>',
        unsafe_allow_html=True,
    )
