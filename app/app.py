import streamlit as st
from PIL import Image

from model import load_model, predict, CLASSES
from grad import generate_gradcam


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Breast MRI Classification",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Healthcare theme
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #F4F9FA 0%, #EAF3F5 100%);
    color: #1E293B;
}

section[data-testid="stMain"] > div {
    max-width: 1180px;
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
}

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    background-color: #0F2942 !important;
    color: #E6FFFE !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] strong,
section[data-testid="stSidebar"] div {
    color: #E6FFFE !important;
}

section[data-testid="stSidebar"] code {
    background: rgba(255, 255, 255, 0.14) !important;
    color: #9FE3E5 !important;
    padding: 1px 5px;
    border-radius: 4px;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(230, 255, 254, 0.16);
}

.sidebar-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(8, 127, 140, 0.35);
    border: 1px solid rgba(159, 227, 229, 0.35);
    color: #9FE3E5 !important;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.sidebar-card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    padding: 12px 14px;
    margin-top: 8px;
    font-size: 0.86rem;
    line-height: 1.5;
}

h1, h2, h3, h4 {
    color: #102A43;
    letter-spacing: -0.02em;
}

.header {
    background: linear-gradient(120deg, #0F2942 0%, #087F8C 100%);
    padding: 24px 28px;
    border-radius: 20px;
    color: white;
    margin-bottom: 14px;
    box-shadow: 0 12px 28px rgba(16, 42, 67, 0.14);
}

.header-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 10px;
}

.brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    font-size: 1.4rem;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #E6FFFE;
    font-size: 0.76rem;
    font-weight: 600;
}

.eyebrow {
    color: #9FE3E5;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 4px;
}

.header h1 {
    color: white;
    margin: 0 0 6px;
    font-size: 1.9rem;
}

.header p {
    color: #D9F2F3;
    margin: 0;
    font-size: 0.96rem;
}

.disclaimer {
    background: #FFF9EC;
    padding: 13px 16px;
    border-radius: 12px;
    color: #7C4D00;
    border: 1px solid #F3D69B;
    border-left: 4px solid #E6A23C;
    margin-bottom: 18px;
    font-size: 0.9rem;
    line-height: 1.45;
}

.section-label {
    color: #087F8C;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 2px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #D9E2EC;
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 6px 18px rgba(16, 42, 67, 0.05);
}

.metadata-title {
    color: #102A43;
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 10px;
}

.metric {
    border-bottom: 1px solid #E6EEF2;
    padding: 10px 0;
}

.metric:last-child {
    border-bottom: 0;
    padding-bottom: 0;
}

.metric:first-child {
    padding-top: 0;
}

.metric-label {
    color: #627D98;
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

.metric-value {
    color: #102A43;
    font-weight: 700;
    margin-top: 3px;
    font-size: 0.95rem;
}

.result-card {
    background: #FFFFFF;
    padding: 18px 22px;
    border: 1px solid #D9E2EC;
    border-radius: 16px;
    border-left: 5px solid #087F8C;
    margin-bottom: 16px;
    box-shadow: 0 6px 18px rgba(16, 42, 67, 0.06);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}

.result-card h3 {
    margin: 0;
    color: #627D98;
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.result-card h1 {
    margin: 4px 0 0;
    color: #087F8C;
    font-size: 2rem;
}

.confidence-pill {
    background: #E6F6F7;
    color: #066B76;
    border: 1px solid #B7E4E6;
    border-radius: 12px;
    padding: 10px 16px;
    text-align: right;
}

.confidence-pill span {
    display: block;
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 700;
}

.confidence-pill strong {
    font-size: 1.35rem;
}

.score-card {
    background: #FFFFFF;
    border: 1px solid #D9E2EC;
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: 0 4px 12px rgba(16, 42, 67, 0.04);
}

.score-card.active {
    border-color: #087F8C;
    background: #F6FCFC;
}

.score-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
}

.score-name {
    font-weight: 700;
    color: #102A43;
    font-size: 1rem;
}

.score-pct {
    font-weight: 700;
    color: #087F8C;
    font-size: 1rem;
}

.score-track {
    width: 100%;
    height: 8px;
    background: #E6EEF2;
    border-radius: 999px;
    overflow: hidden;
}

.score-fill {
    height: 100%;
    background: linear-gradient(90deg, #087F8C 0%, #14A3B3 100%);
    border-radius: 999px;
}

.footer-note {
    text-align: center;
    color: #829AB1;
    font-size: 0.78rem;
    padding-top: 24px;
}

.stDivider {
    margin: 1.2rem 0 !important;
}

.stButton > button[kind="primary"] {
    background: #087F8C;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 46px;
}

.stButton > button[kind="primary"]:hover {
    background: #066B76;
}

.stFileUploader {
    background: #FFFFFF;
    border: 1px dashed #7CCED0;
    border-radius: 14px;
    padding: 8px;
}

div[data-testid="stImage"] {
    display: flex;
    justify-content: center;
}

div[data-testid="stImage"] img {
    max-height: 260px !important;
    width: auto !important;
    max-width: 100% !important;
    object-fit: contain;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Quiet navigation rail
# --------------------------------------------------

with st.sidebar:
    st.markdown('<div class="sidebar-badge">Research Prototype</div>', unsafe_allow_html=True)
    st.markdown("## Breast MRI\n### Classification Assistant")
    st.markdown("---")
    st.markdown("**Workflow**")
    st.markdown("1. Upload an MRI slice (`JPG` / `PNG`)\n2. Run `CNNScratch` inference\n3. Inspect scores & Grad-CAM")
    st.markdown("---")
    st.markdown("**ACR Categories**")
    st.markdown(
        '<div class="sidebar-card">'
        "<strong>Classes:</strong> ACR2, ACR3, ACR4, ACR5<br>"
        "<strong>Input:</strong> 192 × 256 px grayscale<br>"
        "<strong>Phases:</strong> W0–W7 MRI series"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    if "prediction" in st.session_state:
        if st.button("Clear Analysis", use_container_width=True):
            for key in ("prediction", "scores", "gradcam", "original", "file_id"):
                st.session_state.pop(key, None)
            st.rerun()
    st.caption("Academic research prototype · Not for clinical use")


# --------------------------------------------------
# Header & Disclaimer
# --------------------------------------------------

st.markdown("""
<div class="header">
    <div class="header-top">
        <div class="brand-mark">✚</div>
        <div class="status-pill">● Academic Research · Grad-CAM Enabled</div>
    </div>
    <div class="eyebrow">Clinical AI research workspace</div>
    <h1>Breast MRI Classification Assistant</h1>
    <p>Upload a breast MRI image to evaluate ACR category scores and inspect Grad-CAM visual explanations.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
    <strong>Research prototype — Not for medical diagnosis.</strong>
    This application is developed for academic purposes only. Predictions and heatmaps must not be used for clinical decisions.
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Load model
# --------------------------------------------------

@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()


# --------------------------------------------------
# Step 1: Image upload
# --------------------------------------------------

st.markdown('<div class="section-label">Step 1 · Image input</div>', unsafe_allow_html=True)
st.subheader("MRI Image Analysis")

uploaded_file = st.file_uploader(
    "Upload a breast MRI image (JPG, JPEG, or PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("file_id") != file_id:
        for key in ("prediction", "scores", "gradcam", "original"):
            st.session_state.pop(key, None)
        st.session_state["file_id"] = file_id

    image = Image.open(uploaded_file).convert("RGB")
    file_size_kb = uploaded_file.size / 1024

    col1, col2 = st.columns([1.25, 0.75], gap="large")

    with col1:
        with st.container(border=True):
            st.markdown("#### Selected MRI Image")
            st.image(image, width=280)

    with col2:
        st.markdown('<div class="metadata-title">Image information</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="panel">'
            f'<div class="metric"><div class="metric-label">Filename</div><div class="metric-value">{uploaded_file.name}</div></div>'
            f'<div class="metric"><div class="metric-label">Dimensions</div><div class="metric-value">{image.width} × {image.height} px ({file_size_kb:.1f} KB)</div></div>'
            f'<div class="metric"><div class="metric-label">Model preprocessing</div><div class="metric-value">192 × 256 px · Grayscale</div></div>'
            f'<div class="metric"><div class="metric-label">Status</div><div class="metric-value" style="color:#087F8C">Ready for analysis</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.write("")

    if st.button("Analyze MRI Image", type="primary", use_container_width=True):
        with st.spinner("Running model inference and generating Grad-CAM..."):
            try:
                predicted_class, scores = predict(model, image)
                gradcam_image = generate_gradcam(model, image)

                st.session_state["prediction"] = predicted_class
                st.session_state["scores"] = scores
                st.session_state["gradcam"] = gradcam_image
                st.session_state["original"] = image
            except Exception as error:
                st.error(f"Analysis failed: {error}")


# --------------------------------------------------
# Step 2 & 3: Display results
# --------------------------------------------------

if "prediction" in st.session_state:
    st.divider()
    st.markdown('<div class="section-label">Step 2 · Model output</div>', unsafe_allow_html=True)
    st.subheader("Classification Results")

    predicted_class = st.session_state["prediction"]
    scores = st.session_state["scores"]
    top_score = max(float(s) for s in scores) * 100

    res_col, prof_col = st.columns([0.85, 1.35], gap="large")

    with res_col:
        st.markdown(f"""
        <div class="result-card" style="height: 100%; margin-bottom: 0;">
            <div>
                <h3>Predicted Category</h3>
                <h1>{predicted_class}</h1>
            </div>
            <div class="confidence-pill">
                <span>Top Score</span>
                <strong>{top_score:.2f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with prof_col:
        score_col1, score_col2 = st.columns(2, gap="small")

        for index, class_name in enumerate(CLASSES):
            pct = float(scores[index]) * 100
            is_top = class_name == predicted_class
            card_class = "score-card active" if is_top else "score-card"
            column = score_col1 if index < 2 else score_col2

            with column:
                st.markdown(
                    f'<div class="{card_class}">'
                    f'<div class="score-header">'
                    f'<span class="score-name">{class_name}</span>'
                    f'<span class="score-pct">{pct:.2f}%</span>'
                    f'</div>'
                    f'<div class="score-track"><div class="score-fill" style="width: {pct:.2f}%;"></div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    st.caption("Scores are softmax outputs, not clinically calibrated probabilities.")

    # Grad-CAM
    st.divider()
    st.markdown('<div class="section-label">Step 3 · Visual explanation</div>', unsafe_allow_html=True)
    grad_head_col, grad_sel_col = st.columns([1.4, 0.8], gap="medium")
    with grad_head_col:
        st.subheader("Model Explainability — Grad-CAM")
    with grad_sel_col:
        target_option = st.selectbox(
            "Inspect Grad-CAM for class",
            options=CLASSES,
            index=CLASSES.index(predicted_class),
            help="Switch target class to see which image regions influenced that specific ACR score.",
        )

    target_idx = CLASSES.index(target_option)
    display_gradcam = (
        st.session_state["gradcam"]
        if target_option == predicted_class
        else generate_gradcam(model, st.session_state["original"], target_class=target_idx)
    )

    grad_col1, grad_col2 = st.columns(2, gap="large")

    with grad_col1:
        with st.container(border=True):
            st.markdown("#### Original Image")
            st.image(st.session_state["original"], width=280)

    with grad_col2:
        with st.container(border=True):
            st.markdown(f"#### Grad-CAM Overlay ({target_option})")
            st.image(display_gradcam, width=280)

    st.caption(
        "The heatmap highlights image regions that influenced the selected class score. "
        "It does not identify or segment medical lesions."
    )

st.markdown(
    '<div class="footer-note">Breast MRI Classification Assistant · Academic research prototype</div>',
    unsafe_allow_html=True,
)
