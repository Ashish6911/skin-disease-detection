# -*- coding: utf-8 -*-
"""
app.py  –  DermaScan AI  –  Streamlit Web Application
Run:
    cd DermaScan-AI
    streamlit run app.py
"""

import os, sys, io

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from PIL import Image

from src.preprocessing import LABEL_INFO, NUM_CLASSES
from src.utils import (MODEL_PATH, get_class_color,
                       get_risk_level, load_image_from_upload, model_exists)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DermaScan AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Reset & base */
html, body, [class*="css"], .stApp {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
.stApp { background: #eef2f7 !important; }

/* Remove default streamlit padding */
.block-container { padding-top: 1.5rem !important; padding-bottom: 2rem !important; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #60a5fa 100%);
    padding: 2.2rem 2.5rem;
    border-radius: 18px;
    color: #fff;
    margin-bottom: 1.8rem;
}
.hero h1 { font-size: 2.4rem; font-weight: 800; margin: 0 0 0.3rem; letter-spacing: -0.5px; }
.hero p  { font-size: 1.05rem; opacity: .88; margin: 0; }

/* ── Stat cards row ── */
.stat-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
.stat-card {
    flex: 1; min-width: 130px;
    background: #fff;
    border-radius: 14px;
    padding: 1.1rem 1rem;
    text-align: center;
    border: 1px solid #dde3ec;
    box-shadow: 0 2px 8px rgba(30,58,138,.07);
}
.stat-val  { font-size: 1.9rem; font-weight: 800; color: #1e3a8a; line-height: 1.1; }
.stat-lbl  { font-size: 0.72rem; color: #6b7280; text-transform: uppercase;
             letter-spacing: .05em; margin-top: .25rem; }

/* ── Info card (pure HTML, self-contained) ── */
.icard {
    background: #fff;
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    border: 1px solid #dde3ec;
    box-shadow: 0 2px 8px rgba(30,58,138,.06);
    margin-bottom: 1rem;
    height: 100%;
}
.icard-title {
    font-size: .78rem; font-weight: 700; color: #2563eb;
    text-transform: uppercase; letter-spacing: .07em; margin-bottom: .8rem;
    border-bottom: 2px solid #eff2f8; padding-bottom: .45rem;
}
.icard p, .icard li { font-size: .92rem; color: #374151; line-height: 1.6; }

/* ── Badge pill ── */
.pill {
    display: inline-block;
    padding: .28rem .9rem;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 700;
    color: #fff;
    margin: .15rem .2rem .15rem 0;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #1e3a8a 0%, #1e40af 100%) !important;
    padding-top: 1rem;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div { color: #e0e7ff !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #fff !important; }
section[data-testid="stSidebar"] hr  { border-color: rgba(255,255,255,.2) !important; }
/* radio buttons */
section[data-testid="stSidebar"] .stRadio label { color: #bfdbfe !important; }
section[data-testid="stSidebar"] .stRadio [data-checked="true"] label { color: #fff !important; font-weight:700; }

/* ── Disclaimer box ── */
.warn-box {
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: .9rem 1.2rem;
    font-size: .88rem;
    color: #78350f;
    margin-top: 1.4rem;
}

/* ── Confidence bar (self-contained in HTML) ── */
.cbar-wrap { margin: .3rem 0 .65rem; }
.cbar-row  { display: flex; justify-content: space-between;
             font-size: .82rem; color: #4b5563; margin-bottom: 3px; }
.cbar-bg   { background: #e5e7eb; border-radius: 999px; height: 11px; overflow: hidden; }
.cbar-fill { height: 11px; border-radius: 999px; }

/* ── Result highlight ── */
.result-box {
    background: #f0f7ff;
    border: 2px solid #2563eb;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.result-name { font-size: 1.5rem; font-weight: 800; color: #1e3a8a; margin-bottom: .3rem; }
.result-conf { font-size: 1rem; color: #374151; }

/* ── Table style ── */
.styled-table { width:100%; border-collapse:collapse; font-size:.88rem; }
.styled-table th { background:#eff6ff; color:#1e3a8a; padding:.5rem .8rem;
                   text-align:left; border-bottom:2px solid #bfdbfe; }
.styled-table td { padding:.45rem .8rem; border-bottom:1px solid #f1f5f9; color:#374151; }
.styled-table tr:last-child td { border-bottom:none; }
</style>
""", unsafe_allow_html=True)


# ── Cached model loader ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_cached():
    if not model_exists():
        return None
    from tensorflow import keras          # type: ignore[import]
    return keras.models.load_model(MODEL_PATH)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 DermaScan AI")
    st.markdown("**AI-powered skin lesion classifier**")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🔍 Analyze Image", "📊 Model Info", "ℹ️ About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Dataset:** DermaMNIST (HAM10000)")
    st.markdown("**Classes:** 7 skin lesion types")
    st.markdown("**Model:** Custom CNN")
    st.markdown("---")
    st.caption("⚠️ For educational use only.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>🔬 DermaScan AI</h1>
        <p>AI-Powered Skin Lesion Classification &nbsp;·&nbsp; Educational Project</p>
    </div>""", unsafe_allow_html=True)

    # Stat row
    st.markdown("""
    <div class="stat-row">
        <div class="stat-card"><div class="stat-val">10,015</div><div class="stat-lbl">Total Images</div></div>
        <div class="stat-card"><div class="stat-val">7</div><div class="stat-lbl">Disease Classes</div></div>
        <div class="stat-card"><div class="stat-val">28×28</div><div class="stat-lbl">Native Resolution</div></div>
        <div class="stat-card"><div class="stat-val">CNN</div><div class="stat-lbl">Model Type</div></div>
    </div>""", unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="medium")

    with col_a:
        st.markdown("""
        <div class="icard">
            <div class="icard-title">🎯 Project Overview</div>
            <p><strong>DermaScan AI</strong> uses a Convolutional Neural Network trained on the
            <strong>HAM10000 / DermaMNIST</strong> dataset to classify skin lesion images into
            7 categories. Upload any dermoscopic image and get an instant AI prediction with
            confidence scores.</p>
            <p>Built for educational purposes to demonstrate deep learning applied to medical imaging.</p>
        </div>""", unsafe_allow_html=True)

    # Build detectable conditions HTML
    conds_html = '<div class="icard"><div class="icard-title">📋 Detectable Conditions</div>'
    for idx in range(NUM_CLASSES):
        code, name, _ = LABEL_INFO[idx]
        color = get_class_color(idx)
        conds_html += (
            f'<span class="pill" style="background:{color}">{code.upper()}</span>'
            f'&nbsp;<strong style="font-size:.9rem;color:#1f2937">{name}</strong><br style="margin:.1rem">'
        )
    conds_html += "</div>"
    with col_b:
        st.markdown(conds_html, unsafe_allow_html=True)

    st.markdown("""
    <div class="warn-box">
        ⚠️ <strong>Medical Disclaimer:</strong> DermaScan AI is an educational demonstration.
        Predictions are <strong>not</strong> medical diagnoses and must <strong>never</strong>
        replace professional dermatological consultation.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYZE IMAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Analyze Image":

    st.markdown("""
    <div class="hero">
        <h1>🔍 Analyze Skin Image</h1>
        <p>Upload a dermoscopic image and receive an AI-powered classification.</p>
    </div>""", unsafe_allow_html=True)

    model = load_model_cached()
    if model is None:
        st.error(
            "**Trained model not found.**  \n"
            "Run training first:  \n```\ncd DermaScan-AI\npython train.py\n```"
        )
        st.stop()

    uploaded = st.file_uploader(
        "Upload a skin lesion image (JPG / JPEG / PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is not None:
        col_img, col_res = st.columns([1, 1.6], gap="large")

        with col_img:
            img_array = load_image_from_upload(uploaded)
            pil_img = Image.fromarray(img_array)
            st.markdown("""
            <div class="icard-title" style="font-size:.78rem;font-weight:700;color:#2563eb;
                 text-transform:uppercase;letter-spacing:.07em;margin-bottom:.6rem">
                🖼️ Image Preview
            </div>""", unsafe_allow_html=True)
            st.image(pil_img, use_container_width=True)
            st.caption(
                f"Size: {img_array.shape[1]} × {img_array.shape[0]} px  |  "
                f"Channels: {img_array.shape[2]} (RGB)"
            )

        with col_res:
            analyze_btn = st.button(
                "🔬 Analyze Image", use_container_width=True, type="primary"
            )

            if analyze_btn:
                with st.spinner("Running model inference …"):
                    from predict import predict_image
                    result = predict_image(img_array, model=model)

                pred_label  = result["predicted_label"]
                pred_code   = result["predicted_code"]
                confidence  = result["confidence"]
                description = result["description"]
                risk_label, risk_color = get_risk_level(result["predicted_class"])
                pred_color  = get_class_color(result["predicted_class"])

                # Result highlight box
                st.markdown(f"""
                <div class="result-box">
                    <div class="result-name" style="color:{pred_color}">
                        {pred_label}
                        <span class="pill" style="background:{risk_color};font-size:.72rem;
                              vertical-align:middle;margin-left:.5rem">{risk_label}</span>
                    </div>
                    <div class="result-conf">
                        Code: <strong>{pred_code.upper()}</strong>
                        &nbsp;&nbsp;|&nbsp;&nbsp;
                        Confidence: <strong>{confidence:.1f}%</strong>
                    </div>
                </div>""", unsafe_allow_html=True)

                # Progress bar (native Streamlit)
                st.progress(int(confidence) / 100)

                st.info(f"**About this condition:** {description}")

                # Probability bars (self-contained HTML block)
                st.markdown("""
                <div style="margin-top:1rem">
                    <div class="icard-title" style="font-size:.78rem;font-weight:700;
                         color:#2563eb;text-transform:uppercase;letter-spacing:.07em;
                         margin-bottom:.8rem">📊 Class Probabilities</div>
                """, unsafe_allow_html=True)

                bars_html = ""
                for entry in result["all_probabilities"]:
                    bc = get_class_color(entry["class_idx"])
                    w  = max(entry["prob"], 0.5)   # min visible bar width
                    bars_html += f"""
                    <div class="cbar-wrap">
                      <div class="cbar-row">
                        <span>{entry['label']}</span>
                        <strong>{entry['prob']:.1f}%</strong>
                      </div>
                      <div class="cbar-bg">
                        <div class="cbar-fill" style="width:{w:.1f}%;background:{bc}"></div>
                      </div>
                    </div>"""
                st.markdown(bars_html + "</div>", unsafe_allow_html=True)

                st.markdown("""
                <div class="warn-box" style="margin-top:1rem">
                    ⚠️ This AI prediction is for <strong>educational purposes only</strong>
                    and is <strong>not</strong> a clinical diagnosis.
                    Consult a qualified dermatologist for medical advice.
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL INFO
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Info":

    st.markdown("""
    <div class="hero">
        <h1>📊 Model Information</h1>
        <p>Architecture details, training configuration and evaluation results.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown("""
        <div class="icard">
        <div class="icard-title">🏗️ CNN Architecture</div>
        <table class="styled-table">
          <tr><th>Layer</th><th>Details</th></tr>
          <tr><td>Input</td><td>64 × 64 × 3 RGB</td></tr>
          <tr><td>Conv Block 1</td><td>32 filters, 3×3 · BN · MaxPool · Dropout 0.25</td></tr>
          <tr><td>Conv Block 2</td><td>64 filters, 3×3 · BN · MaxPool · Dropout 0.25</td></tr>
          <tr><td>Conv Block 3</td><td>128 filters, 3×3 · BN · MaxPool · Dropout 0.30</td></tr>
          <tr><td>GlobalAvgPool</td><td>Spatial → feature vector</td></tr>
          <tr><td>Dense</td><td>256 units · ReLU · BN · Dropout 0.40</td></tr>
          <tr><td>Output</td><td>7 units · Softmax</td></tr>
        </table>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="icard">
        <div class="icard-title">⚙️ Training Configuration</div>
        <table class="styled-table">
          <tr><th>Parameter</th><th>Value</th></tr>
          <tr><td>Optimizer</td><td>Adam (lr = 0.001)</td></tr>
          <tr><td>Loss</td><td>Sparse Categorical Cross-Entropy</td></tr>
          <tr><td>Batch Size</td><td>64</td></tr>
          <tr><td>Max Epochs</td><td>40</td></tr>
          <tr><td>Early Stopping</td><td>patience = 8, restores best weights</td></tr>
          <tr><td>LR Scheduler</td><td>ReduceLROnPlateau (factor 0.5, patience 4)</td></tr>
          <tr><td>Class Weights</td><td>Balanced (sklearn)</td></tr>
          <tr><td>Augmentation</td><td>Flip · Brightness · Contrast · Saturation</td></tr>
        </table>
        </div>""", unsafe_allow_html=True)

    # Dataset distribution chart
    st.markdown("""
    <div class="icard-title" style="font-size:.78rem;font-weight:700;color:#2563eb;
         text-transform:uppercase;letter-spacing:.07em;margin:1.2rem 0 .6rem">
        📂 Dataset Class Distribution
    </div>""", unsafe_allow_html=True)

    class_counts = {"nv": 6705, "mel": 1113, "bkl": 1099,
                    "bcc": 514,  "akiec": 327, "vasc": 142, "df": 115}
    labels_full = [LABEL_INFO[i][1] for i in range(NUM_CLASSES)]
    codes       = [LABEL_INFO[i][0] for i in range(NUM_CLASSES)]
    counts      = [class_counts[c]  for c in codes]
    colors_mpl  = [get_class_color(i) for i in range(NUM_CLASSES)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.8))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    bars = ax.barh(labels_full, counts, color=colors_mpl, edgecolor="white",
                   linewidth=0.6, height=0.65)
    ax.bar_label(bars, padding=5, fontsize=9, color="#374151")
    ax.set_xlabel("Number of samples", fontsize=9, color="#6b7280")
    ax.set_title("DermaMNIST – Class Distribution", fontsize=12,
                 fontweight="bold", color="#1e3a8a", pad=10)
    ax.tick_params(axis="both", labelsize=9, colors="#374151")
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#e5e7eb")
    ax.set_xlim(0, max(counts) * 1.13)
    plt.tight_layout(pad=1.0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    st.image(buf, use_container_width=True)

    # Reports (generated after training)
    reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    cm_path     = os.path.join(reports_dir, "confusion_matrix.png")
    hist_path   = os.path.join(reports_dir, "model_evaluation.png")
    rep_path    = os.path.join(reports_dir, "classification_report.txt")

    if os.path.exists(hist_path) or os.path.exists(cm_path):
        st.markdown("""
        <div class="icard-title" style="font-size:.78rem;font-weight:700;color:#2563eb;
             text-transform:uppercase;letter-spacing:.07em;margin:1.4rem 0 .6rem">
            📈 Evaluation Reports
        </div>""", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="medium")
        if os.path.exists(hist_path):
            c1.image(hist_path, caption="Training History", use_container_width=True)
        if os.path.exists(cm_path):
            c2.image(cm_path,   caption="Confusion Matrix",  use_container_width=True)

    if os.path.exists(rep_path):
        with open(rep_path, encoding="utf-8") as f:
            st.code(f.read(), language="text")
    else:
        st.info("📋 Run `python train.py` to generate evaluation reports.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":

    st.markdown("""
    <div class="hero">
        <h1>ℹ️ About DermaScan AI</h1>
        <p>Project background, disease descriptions, and references.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="icard">
    <div class="icard-title">🔬 About the Project</div>
    <p><strong>DermaScan AI</strong> is an educational AI/ML project demonstrating the application of
    deep learning in dermatology image classification. It is trained on the publicly available
    <strong>HAM10000</strong> dataset (Human Against Machine with 10 000 training images),
    distributed as the <strong>DermaMNIST</strong> benchmark.</p>
    <p>The goal is to show how a CNN can distinguish between 7 types of skin lesions and how
    such a model is deployed as an interactive web application.</p>
    </div>""", unsafe_allow_html=True)

    # Disease descriptions
    disease_rows = ""
    for idx in range(NUM_CLASSES):
        code, name, desc = LABEL_INFO[idx]
        color = get_class_color(idx)
        disease_rows += f"""
        <tr>
          <td><span class="pill" style="background:{color}">{code.upper()}</span></td>
          <td><strong>{name}</strong></td>
          <td style="color:#6b7280">{desc}</td>
        </tr>"""

    st.markdown(f"""
    <div class="icard">
    <div class="icard-title">🩺 Disease Descriptions</div>
    <table class="styled-table">
      <tr><th>Code</th><th>Condition</th><th>Description</th></tr>
      {disease_rows}
    </table>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="icard">
    <div class="icard-title">📚 References</div>
    <ul>
      <li>Tschandl, P. et al. (2018). <em>The HAM10000 dataset.</em> Scientific Data.</li>
      <li>Yang, J. et al. (2023). <em>MedMNIST v2.</em> Scientific Data.</li>
      <li><a href="https://medmnist.com" target="_blank">MedMNIST Official Website</a></li>
      <li><a href="https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection"
             target="_blank">HAM10000 on Kaggle</a></li>
    </ul>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="warn-box">
        ⚠️ <strong>Disclaimer:</strong> DermaScan AI is strictly an educational project.
        It has <strong>not</strong> been validated for clinical use. Never use AI-generated
        predictions as a substitute for professional medical advice, diagnosis, or treatment.
    </div>""", unsafe_allow_html=True)
