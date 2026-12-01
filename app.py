import hashlib
import io
import logging
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Breast Histopathology Classification | Research AI",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    '''
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp label, .stApp button, .stApp input,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMetricValue"],
.stApp [data-baseweb="select"], .stApp [data-baseweb="tab"] {
    font-family: 'Manrope', 'Segoe UI', system-ui, sans-serif;
}

.stApp {
    background: #eff3f7;
    color: #111827;
}

.block-container {
    max-width: 1120px;
    padding: 2rem 1.5rem 1rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
}

[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
}

[data-testid="stFileUploaderDropzone"] {
    background: #ffffff;
    border: 1px dashed #a1a1aa;
    border-radius: 14px;
    min-height: 150px;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #e9edf3;
    color: #172033;
    border: none;
}

.stButton button[kind="primary"] {
    background: #0c8f82;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
}

.stButton button[kind="primary"]:hover {
    background: #08776d;
}

.hero {
    text-align: center;
    margin: 10px 0 24px;
}

.hero .tag {
    display: inline-block;
    background: #dce5fb;
    color: #405db5;
    border-radius: 999px;
    padding: 5px 14px;
    font-size: 13px;
    font-weight: 600;
}

.hero h1 {
    font-size: 33px;
    letter-spacing: -0.7px;
    margin: 10px 0 6px;
    padding: 0;
    color: #0f172a;
}

.hero p {
    color: #64748b;
    margin: 0;
    font-size: 15px;
}

.result {
    text-align: center;
    padding: 16px 0 8px;
}

.ring {
    width: 138px;
    height: 138px;
    margin: 0 auto 14px;
    position: relative;
}

.ring svg {
    width: 100%;
    height: 100%;
    transform: rotate(-90deg);
}

.ring-copy {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.ring-copy b {
    font-size: 29px;
    color: #111827;
    line-height: 1.1;
}

.ring-copy small {
    color: #64748b;
    font-size: 12px;
}

.result-label {
    font-size: 22px;
    font-weight: 800;
    display: block;
    margin-top: 2px;
}

.metric-row {
    margin-top: 18px;
}

.bar-label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 14px;
    color: #334155;
    margin: 0 0 8px;
}

.track {
    height: 8px;
    background: #e5e7ef;
    border-radius: 999px;
    overflow: hidden;
}

.track i {
    display: block;
    height: 100%;
    border-radius: 999px;
}

.heatmap-title {
    font-size: 18px;
    font-weight: 800;
    margin: 22px 0 12px;
    color: #0f172a;
}

.footer-note {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    margin: 20px 0 6px;
}

.performance-note {
    color: #64748b;
    font-size: 15px;
    margin-bottom: 10px;
}
</style>
''',
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def engine():
    from inference import Engine

    return Engine()


def result_markup(result):
    score = float(result["score"]) if result else 0.0
    p_malignant = float(result["p"]) if result else 0.0
    p_benign = 1.0 - p_malignant if result else 0.0
    color = "#0c8f82" if result and result["label"] == "benign" else "#e11d48" if result else "#94a3b8"
    label = result["label"].upper() if result else "AWAITING IMAGE"
    score_text = f"{score:.1%}" if result else "—"
    benign_text = f"{p_benign:.1%}" if result else "—"
    malignant_text = f"{p_malignant:.1%}" if result else "—"
    benign_width = p_benign * 100 if result else 0
    malignant_width = p_malignant * 100 if result else 0

    return f'''
    <div class="result">
        <div class="ring">
            <svg viewBox="0 0 120 120" aria-hidden="true">
                <circle cx="60" cy="60" r="51" fill="none" stroke="#e5e7ef" stroke-width="9"></circle>
                <circle cx="60" cy="60" r="51" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="round" pathLength="100" stroke-dasharray="{score*100:.5f} 100"></circle>
            </svg>
            <div class="ring-copy">
                <b>{score_text}</b>
                <small>Model score</small>
            </div>
        </div>
        <span class="result-label" style="color:{color};">{label}</span>
    </div>

    <div class="metric-row">
        <div class="bar-label"><span>Benign</span><span>{benign_text}</span></div>
        <div class="track"><i style="width:{benign_width:.2f}%; background:#09a997;"></i></div>
    </div>

    <div class="metric-row">
        <div class="bar-label"><span>Malignant</span><span>{malignant_text}</span></div>
        <div class="track"><i style="width:{malignant_width:.2f}%; background:#f01259;"></i></div>
    </div>
    '''


def clear_prediction():
    st.session_state.pop("result", None)
    st.session_state.pop("result_key", None)


def select_image(widget_key):
    uploaded = st.session_state.get(widget_key)
    if uploaded is None:
        return

    clear_prediction()
    st.session_state.pop("upload_error", None)

    try:
        data = uploaded.getvalue()
        if not data or len(data) > 10 * 1024**2:
            raise ValueError("Image must be between 1 byte and 10 MB.")

        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Please upload a JPG or PNG image.")
            if image.width * image.height > 25_000_000:
                raise ValueError("Image dimensions exceed the supported limit.")

            preview = image.convert("RGB")
            preview.thumbnail((1000, 360), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            preview.save(buffer, format="PNG")

        st.session_state.selected_image = {
            "data": data,
            "name": uploaded.name,
            "preview": buffer.getvalue(),
            "key": hashlib.sha256(data).hexdigest(),
        }
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        st.session_state.pop("selected_image", None)
        st.session_state.upload_error = str(exc)


def change_image():
    st.session_state.pop("selected_image", None)
    st.session_state.pop("upload_error", None)
    clear_prediction()
    st.session_state.uploader_generation = st.session_state.get("uploader_generation", 0) + 1


analysis, performance, about = st.tabs(["Analysis", "Performance", "About"])

with analysis:
    st.markdown(
        '''
        <div class="hero">
            <span class="tag">Dual-Backbone Ensemble Learning</span>
            <h1>Breast Histopathology Image Classification</h1>
            <p>Deep learning-based classification of benign and malignant breast tissue images.</p>
        </div>
        ''',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(border=True):
            selected = st.session_state.get("selected_image")

            if selected is None:
                st.markdown("#### Upload medical image")
                uploader_key = f"medical_upload_{st.session_state.get('uploader_generation', 0)}"
                st.file_uploader(
                    "Upload medical image",
                    type=["jpg", "jpeg", "png"],
                    label_visibility="collapsed",
                    key=uploader_key,
                    on_change=select_image,
                    args=(uploader_key,),
                )
                if st.session_state.get("upload_error"):
                    st.error(st.session_state.upload_error)
            else:
                st.markdown("#### Uploaded medical image")
                st.image(selected["preview"], use_container_width=True)
                st.caption(f"{selected['name']} · {len(selected['data']) / 1024**2:.1f} MB")
                st.button("Change image", on_click=change_image, use_container_width=True)

            data = selected["data"] if selected else None
            key = selected["key"] if selected else None

            if st.session_state.get("result_key") != key:
                clear_prediction()

            st.selectbox("Select trained model", ["Default trained model (Ensemble)"])

            if st.button("Analyze image", type="primary", use_container_width=True, disabled=not data):
                st.session_state.pop("result", None)
                try:
                    with st.spinner("Analyzing image…"):
                        from inference import decode

                        rgb = decode(data)
                        st.session_state.result = engine().predict(rgb, heatmap=True)
                        st.session_state.result_key = key
                except FileNotFoundError:
                    st.error("Model weights missing. Check the models folders.")
                except (ValueError, OSError):
                    logging.exception("Image or model error")
                    st.error("Could not analyze this image. Check the image format and model configuration.")
                except Exception:
                    logging.exception("Inference failed")
                    st.error("Analysis failed. Check the application logs.")

    with right:
        with st.container(border=True):
            st.markdown("#### Prediction results")
            result = st.session_state.get("result") if data else None
            st.markdown(result_markup(result), unsafe_allow_html=True)

            if result:
                if result["uncertain"]:
                    st.warning("Score is close to the decision threshold.")

                if result.get("overlay") is not None:
                    st.markdown('<div class="heatmap-title">Grad-CAM++ heatmap</div>', unsafe_allow_html=True)
                    st.image(result["overlay"], use_container_width=True, clamp=True)

                    buffer = io.BytesIO()
                    Image.fromarray(result["overlay"]).save(buffer, format="PNG")
                    st.download_button(
                        "Download heatmap image",
                        data=buffer.getvalue(),
                        file_name="gradcam_heatmap.png",
                        mime="image/png",
                        use_container_width=True,
                    )

    st.markdown(
        '<div class="footer-note">© 2026 · Research and educational purposes only.</div>',
        unsafe_allow_html=True,
    )

with performance:
    st.markdown('<div class="performance-note"><strong>Patient-Level Split · 2,373 Images.</strong></div>', unsafe_allow_html=True)
    x, y, z = st.columns(3)
    x.metric("Accuracy", "97.01%")
    y.metric("Sensitivity", "98.28%")
    z.metric("ROC-AUC", "0.9955")

    comparison_df = pd.DataFrame(
        [
            ["EfficientNetV2S", "0.9452", "0.9783", "0.9411", "0.9543", "0.9593", "0.9871"],
            ["DenseNet121", "0.9600", "0.9910", "0.9503", "0.9812", "0.9702", "0.9943"],
            ["Ensemble", "0.9701", "0.9738", "0.9828", "0.9422", "0.9783", "0.9955"],
        ],
        columns=["Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "ROC-AUC"],
    ).set_index("Model")
    st.table(comparison_df)

    st.subheader("Confusion matrices")
    cm_df = pd.DataFrame(
        [[710, 34, 96, 1533], [730, 14, 81, 1548], [701, 43, 28, 1601]],
        index=["EfficientNetV2S", "DenseNet121", "Ensemble"],
        columns=["TN", "FP", "FN", "TP"],
    )
    st.table(cm_df)

    st.subheader("Ensemble per-class report")
    report_df = pd.DataFrame(
        [
            ["0.9616", "0.9422", "0.9518"],
            ["0.9738", "0.9828", "0.9783"],
            ["0.9677", "0.9625", "0.9651"],
            ["0.9700", "0.9701", "0.9700"],
        ],
        index=["Benign", "Malignant", "Macro avg", "Weighted avg"],
        columns=["Precision", "Recall", "F1"],
    )
    st.table(report_df)

with about:
    st.subheader(
        "A Dual-Backbone Ensemble Framework with Grad-CAM++-Guided Weak Segmentation for Interpretable Breast Cancer Classification and Tumor Localization on Histopathological Images"
    )
    st.write("Daffodil International University · Department of Computer Science and Engineering")
    st.subheader("Research team")
    st.write("Student: Abdey Rabby")
    st.write("Student: Jannatun Naima Jannat")
    st.write("Supervisor: Md Assaduzzaman")
    st.write("Co-supervisor: Raja Tariqul Hasan Tusher")
