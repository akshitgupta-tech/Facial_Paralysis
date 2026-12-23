"""Streamlit web application for ResNet50 facial paralysis inference.

Supports loading ``model.keras`` from:
1. A local path (``MODEL_PATH`` environment variable, ``./weights/model.keras``, or ``./model.keras``)
2. Automatic download via ``MODEL_URL`` environment variable (e.g. GitHub Release or Hugging Face)
3. Direct ``.keras`` file upload in the sidebar as a fallback
"""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 224
LABELS = {0: "Non-Stroke", 1: "Stroke"}
COLORS = {0: "#2ecc71", 1: "#e74c3c"}
DEFAULT_THRESHOLD = 0.5
DEFAULT_WEIGHTS_CACHE = Path(__file__).resolve().parent / "weights" / "model.keras"


def preprocess_for_resnet50(image: Image.Image, img_size: int = IMG_SIZE) -> np.ndarray:
    """Convert a PIL image (with EXIF orientation fixed) to a ResNet50-normalized batch tensor.

    Applies Caffe-style ResNet50 preprocessing (RGB -> BGR and ImageNet channel
    mean subtraction ``[103.939, 116.779, 123.68]``), matching
    ``tensorflow.keras.applications.resnet50.preprocess_input`` without requiring
    TensorFlow to be imported during preprocessing or unit tests.
    """
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.asarray(oriented, dtype=np.uint8)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)

    # Match keras.applications.resnet50.preprocess_input (mode='caffe'): RGB->BGR + mean sub.
    bgr = resized[..., ::-1].astype(np.float32)
    bgr[..., 0] -= 103.939
    bgr[..., 1] -= 116.779
    bgr[..., 2] -= 123.68
    return np.expand_dims(bgr, axis=0)


def predict_image(
    model: Any,
    image: Image.Image,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[int, float, float]:
    """Run single-image binary inference and return ``(class_idx, confidence, stroke_prob)``."""
    batch = preprocess_for_resnet50(image)
    raw = np.asarray(model.predict(batch, verbose=0), dtype=np.float64).reshape(-1)
    prob = float(np.clip(raw[0], 0.0, 1.0))
    idx = int(prob >= threshold)
    confidence = prob if idx == 1 else 1.0 - prob
    return idx, confidence, prob


def resolve_model_path(
    explicit_path: str | Path | None = None,
    model_url: str | None = None,
    cache_path: Path = DEFAULT_WEIGHTS_CACHE,
) -> Path | None:
    """Locate ``model.keras`` locally or download it from ``MODEL_URL`` if configured."""
    repo_root = Path(__file__).resolve().parent
    env_path = os.environ.get("MODEL_PATH")
    candidates = [
        Path(p)
        for p in (
            explicit_path,
            env_path,
            cache_path,
            repo_root / "model.keras",
        )
        if p is not None and str(p).strip() != ""
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    url = model_url or os.environ.get("MODEL_URL")
    if url:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, cache_path)
        return cache_path

    return None


def render_app() -> None:
    """Render the Streamlit interface."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(
        page_title="Facial Paralysis Detector",
        page_icon="FP",
        layout="centered",
    )

    @st.cache_resource(show_spinner="Loading Keras ResNet50 model...")
    def load_keras_model(path: str) -> Any:
        import tensorflow as tf

        return tf.keras.models.load_model(path)

    st.title("Facial Paralysis Detection (ResNet50 Demo)")
    st.markdown(
        "Upload one or more face images to classify **Stroke** vs. **Non-Stroke** "
        "facial paralysis using the ResNet50 baseline web model."
    )
    st.caption(
        "Research prototype only — not a certified medical device and not a substitute "
        "for clinical diagnosis."
    )
    st.divider()

    model = None
    loaded_source = None

    with st.sidebar:
        st.header("Model Configuration")
        threshold = st.slider(
            "Decision threshold",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_THRESHOLD,
            step=0.05,
        )

        model_path = resolve_model_path()
        if model_path is not None:
            try:
                model = load_keras_model(str(model_path))
                loaded_source = model_path.name
            except Exception as exc:
                st.error(f"Failed to load `{model_path.name}`:\n\n{exc}")
        else:
            st.info(
                "No local `model.keras` found. Place weights in `weights/model.keras`, "
                "set `MODEL_URL`, or upload a `.keras` file below."
            )
            uploaded_weights = st.file_uploader("Upload `.keras` model", type=["keras"])
            if uploaded_weights is not None:
                tmp_path = Path(tempfile.gettempdir()) / f"uploaded_{uploaded_weights.name}"
                tmp_path.write_bytes(uploaded_weights.getvalue())
                try:
                    model = load_keras_model(str(tmp_path))
                    loaded_source = uploaded_weights.name
                except Exception as exc:
                    st.error(f"Failed to load uploaded model:\n\n{exc}")

        st.divider()
        st.header("Model Status")
        if model is not None:
            st.success(f"Loaded: {loaded_source}")
            st.caption(f"Input shape: {model.input_shape}")
        else:
            st.warning("No model loaded")

        st.divider()
        st.header("About")
        st.markdown(
            "**Architecture:** ResNet50 (ImageNet pretrained)  \n"
            "**Classes:** Non-Stroke / Stroke  \n"
            "**Input:** 224 x 224 RGB  \n"
            "**Preprocessing:** Caffe-style ResNet50 normalization"
        )

    tab_single, tab_batch = st.tabs(["Single Image", "Batch Prediction"])

    with tab_single:
        col_upload, col_result = st.columns([1, 1], gap="large")
        with col_upload:
            st.subheader("Upload Image")
            uploaded = st.file_uploader("Choose a face image", type=["jpg", "jpeg", "png"])
            img = None
            if uploaded is not None:
                img = ImageOps.exif_transpose(Image.open(uploaded))
                st.image(img, caption="Uploaded image", use_container_width=True)

        with col_result:
            st.subheader("Prediction")
            if img is None:
                st.info("Upload an image to run inference.")
            elif model is None:
                st.warning("Load or upload a `.keras` model in the sidebar first.")
            else:
                with st.spinner("Running inference..."):
                    label_idx, confidence, raw_prob = predict_image(
                        model, img, threshold=threshold
                    )

                label = LABELS[label_idx]
                color = COLORS[label_idx]

                st.markdown(
                    f"""
                    <div style="
                        background:{color}22;
                        border:2px solid {color};
                        border-radius:10px;
                        padding:20px;
                        text-align:center;
                    ">
                        <h2 style="color:{color}; margin:0">{label}</h2>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.metric("Confidence", f"{confidence * 100:.1f}%")
                st.divider()
                st.markdown("**Raw Stroke Probability**")
                st.progress(raw_prob, text=f"Stroke probability: {raw_prob:.3f}")

                with st.expander("Details"):
                    st.write(
                        {
                            "stroke_probability": round(raw_prob, 4),
                            "non_stroke_probability": round(1.0 - raw_prob, 4),
                            "predicted_class": label,
                            "threshold": threshold,
                        }
                    )

    with tab_batch:
        st.subheader("Batch Prediction")
        batch_files = st.file_uploader(
            "Upload multiple face images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if batch_files:
            if model is None:
                st.warning("Load or upload a `.keras` model in the sidebar first.")
            else:
                rows = []
                progress = st.progress(0.0, text="Processing batch...")
                for idx, file_obj in enumerate(batch_files):
                    pil_img = ImageOps.exif_transpose(Image.open(file_obj))
                    cls_idx, conf, prob = predict_image(model, pil_img, threshold=threshold)
                    rows.append(
                        {
                            "Filename": file_obj.name,
                            "Prediction": LABELS[cls_idx],
                            "Confidence": f"{conf * 100:.1f}%",
                            "Stroke Prob": round(prob, 4),
                        }
                    )
                    progress.progress(
                        (idx + 1) / len(batch_files),
                        text=f"Processed {file_obj.name}",
                    )
                progress.empty()

                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True)
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results CSV",
                    csv_bytes,
                    file_name="predictions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    render_app()
