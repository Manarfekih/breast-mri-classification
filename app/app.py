
import streamlit as st
import matplotlib.pyplot as plt

from PIL import Image

from model import load_model, predict, CLASSES
from grad import generate_gradcam


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Breast MRI Classification",
    page_icon="🏥",
    layout="wide"
)


# --------------------------------------------------
# Healthcare theme
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #F7FBFC 0%, #EEF6F7 100%);
    color: #243B53;
}

section[data-testid="stMain"] > div {
    max-width: 1180px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

section[data-testid="stSidebar"] {
    background: #102A43;
}

section[data-testid="stSidebar"] * { color: #E6FFFE; }

.brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.28);
    font-size: 1.6rem;
    margin-bottom: 14px;
}

h1, h2, h3, h4 {
    color: #102A43;
    letter-spacing: -0.02em;
}

.header {
    background: linear-gradient(120deg, #102A43 0%, #087F8C 100%);
    padding: 20px 26px;
    border-radius: 20px;
    color: white;
    margin-bottom: 12px;
    box-shadow: 0 12px 28px rgba(16, 42, 67, 0.16);
}

.header h1 {
    color: white;
    margin-bottom: 5px;
}

.header p {
    color: #D9F2F3;
    margin: 0;
}

.result-card {
    background: #FFFFFF;
    padding: 14px 18px;
    border: 1px solid #D9E2EC;
    border-radius: 16px;
    border-left: 5px solid #087F8C;
    margin-bottom: 15px;
    box-shadow: 0 6px 18px rgba(16, 42, 67, 0.06);
}

.result-card h1 { margin: 2px 0 0; color: #087F8C; }
.score-card { background: #FFFFFF; border: 1px solid #D9E2EC; border-radius: 12px; padding: 10px 14px; margin-bottom: 8px; box-shadow: 0 4px 12px rgba(16, 42, 67, 0.05); }
.score-card p { margin: 0; color: #627D98; font-size: 0.85rem; }
.score-card h3 { margin: 0 0 8px; font-size: 1.05rem; }
.eyebrow, .section-label { color: #9FE3E5; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 6px; }
.section-label { color: #087F8C; }
.panel { background: #FFFFFF; border: 1px solid #D9E2EC; border-radius: 14px; padding: 14px; box-shadow: 0 6px 18px rgba(16, 42, 67, 0.06); }
.image-panel { background: #FFFFFF; border: 1px solid #D9E2EC; border-radius: 14px; padding: 10px; box-shadow: 0 6px 18px rgba(16, 42, 67, 0.06); }
.image-panel img { max-height: 300px; object-fit: contain; border-radius: 8px; }
.metadata-title { color: #102A43; font-weight: 700; font-size: 1.02rem; margin-bottom: 14px; }
.metric { border-bottom: 1px solid #E6EEF2; padding: 11px 0; }
.metric:last-child { border-bottom: 0; }
.metric-label { color: #627D98; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.07em; }
.metric-value { color: #102A43; font-weight: 700; margin-top: 3px; }
.explain-card { background: #F8FCFC; border: 1px solid #D9EDEE; border-radius: 14px; padding: 8px; }
.explain-card img { max-height: 280px; object-fit: contain; }
.footer-note { text-align: center; color: #829AB1; font-size: 0.78rem; padding-top: 22px; }
.stDivider { margin: 1rem 0 !important; }
.section-label { margin-top: 0; margin-bottom: 0; }
.stButton > button[kind="primary"] { background: #087F8C; border: 0; border-radius: 10px; font-weight: 700; min-height: 46px; }
.stButton > button[kind="primary"]:hover { background: #066B76; }
.stFileUploader { background: #F8FCFC; border: 1px dashed #7CCED0; border-radius: 12px; padding: 6px; }
.stProgress > div > div > div > div { background: #087F8C; }

.disclaimer {
    background: #FFF8EA;
    padding: 15px;
    border-radius: 10px;
    color: #805500;
    border: 1px solid #F2D49A;
    border-left: 4px solid #E6A23C;
    margin-bottom: 22px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Quiet navigation rail
# --------------------------------------------------

with st.sidebar:
    st.markdown("## Breast MRI\n### Classification Assistant")
    st.markdown("---")
    st.markdown("**Workflow**")
    st.markdown("1. Upload an MRI image\n2. Run the model\n3. Review the explanation")
    st.markdown("---")
    st.caption("Academic research prototype")


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown("""
<div class="header">
    <div class="brand-mark">✚</div>
    <div class="eyebrow">Clinical AI research workspace</div>
    <h1>Breast MRI Classification Assistant</h1>
    <p>Organise image review, model prediction, and visual explanation in one place.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Medical disclaimer
# --------------------------------------------------

st.markdown("""
<div class="disclaimer">
    <strong>Research prototype — Not for medical diagnosis.</strong><br>
    This application is developed for academic purposes.
    Predictions must not be used to make clinical decisions.
</div>
""", unsafe_allow_html=True)

st.write("")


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
# Image upload
# --------------------------------------------------

st.markdown('<div class="section-label">Step 1 · Image input</div>', unsafe_allow_html=True)
st.subheader("MRI Image Analysis")

uploaded_file = st.file_uploader(
    "Upload a breast MRI image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1.25, 0.75], gap="large")

    with col1:
        st.markdown("#### Selected MRI Image")
        st.markdown('<div class="image-panel">', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metadata-title">Image information</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="panel"><div class="metric"><div class="metric-label">Dimensions</div><div class="metric-value">{image.width} × {image.height} pixels</div></div><div class="metric"><div class="metric-label">Model input</div><div class="metric-value">RGB converted to grayscale</div></div><div class="metric"><div class="metric-label">Status</div><div class="metric-value" style="color:#087F8C">Ready for analysis</div></div></div>', unsafe_allow_html=True)

    st.write("")

    if st.button("Analyze MRI Image", type="primary",
                 use_container_width=True):

        with st.spinner("Analyzing MRI image..."):

            try:
                # Prediction
                predicted_class, scores = predict(model, image)

                # Grad-CAM
                gradcam_image = generate_gradcam(
                    model,
                    image
                )

                st.session_state["prediction"] = predicted_class
                st.session_state["scores"] = scores
                st.session_state["gradcam"] = gradcam_image
                st.session_state["original"] = image

            except Exception as error:
                st.error(f"Analysis failed: {error}")


# --------------------------------------------------
# Display results
# --------------------------------------------------

if "prediction" in st.session_state:

    st.divider()
    st.markdown('<div class="section-label">Step 2 · Model output</div>', unsafe_allow_html=True)
    st.subheader("Classification Results")

    predicted_class = st.session_state["prediction"]
    scores = st.session_state["scores"]

    st.markdown(f"""
    <div class="result-card">
        <h3>Predicted Category</h3>
        <h1>{predicted_class}</h1>
    </div>
    """, unsafe_allow_html=True)

    # Class scores
    st.markdown("#### Confidence profile")

    score_col1, score_col2 = st.columns(2)

    for index, class_name in enumerate(CLASSES):

        column = score_col1 if index < 2 else score_col2

        with column:
            st.markdown(f'<div class="score-card"><h3>{class_name}</h3><p>Model score</p>', unsafe_allow_html=True)
            st.progress(float(scores[index]))
            st.markdown(f'<p><b>{scores[index] * 100:.2f}%</b></p></div>', unsafe_allow_html=True)

    st.caption(
        "Scores are softmax outputs, not clinically calibrated probabilities."
    )

    # Grad-CAM
    st.divider()
    st.subheader("Model Explainability — Grad-CAM")

    grad_col1, grad_col2 = st.columns(2)

    with grad_col1:
        st.markdown("#### Original Image")
        st.markdown('<div class="explain-card">', unsafe_allow_html=True)
        st.image(st.session_state["original"], use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with grad_col2:
        st.markdown("#### Grad-CAM Overlay")
        st.markdown('<div class="explain-card">', unsafe_allow_html=True)
        st.image(st.session_state["gradcam"], use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.caption(
        "The heatmap highlights image regions that influenced the "
        "model's selected class score. It does not identify medical lesions."
    )

st.markdown('<div class="footer-note">Breast MRI Classification Assistant · Academic research prototype</div>', unsafe_allow_html=True)
