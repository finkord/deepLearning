"""Interactive Streamlit prototype for Brain Tumor MRI screening and Grad-CAM explainability."""

from __future__ import annotations

import io
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import load_checkpoint, predict_image  # noqa: E402
from src.preprocessing import crop_brain  # noqa: E402

MODELS_DIR = REPO_ROOT / "models"
SAMPLES_DIR = REPO_ROOT / "data" / "samples"
COMPARISON_CSV = REPO_ROOT / "reports" / "model_comparison.csv"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

CLASS_DISPLAY_INFO: dict[str, dict[str, str]] = {
    "glioma": {
        "label": "Glioma Tumor",
        "priority": "High Priority Review",
        "description": (
            "Model patterns match glioma characteristics (a tumor originating in glial cells). "
            "Recommended for prompt specialist radiological review."
        ),
    },
    "meningioma": {
        "label": "Meningioma Tumor",
        "priority": "High Priority Review",
        "description": (
            "Model patterns match meningioma characteristics (a tumor arising from the meninges). "
            "Recommended for specialist radiological review."
        ),
    },
    "pituitary": {
        "label": "Pituitary Tumor",
        "priority": "High Priority Review",
        "description": (
            "Model patterns match pituitary region abnormality. "
            "Recommended for specialist radiological and endocrinological review."
        ),
    },
    "notumor": {
        "label": "No Tumor",
        "priority": "Standard Routine Review",
        "description": (
            "No tumor-like pattern detected by the screening model. "
            "Standard clinical confirmation still applies."
        ),
    },
}


def discover_checkpoints(models_dir: Path = MODELS_DIR) -> list[Path]:
    """Return sorted list of ``.pth`` checkpoint files in ``models_dir``."""
    if not models_dir.is_dir():
        return []
    return sorted(models_dir.glob("*.pth"))


def discover_sample_images(samples_dir: Path = SAMPLES_DIR) -> list[Path]:
    """Return sorted list of sample MRI image files if ``data/samples/`` exists."""
    if not samples_dir.is_dir():
        return []
    return sorted(
        p for p in samples_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def format_class_metadata(raw_class_name: str) -> dict[str, str]:
    """Map raw dataset class key to human-readable label, priority, and description."""
    key = raw_class_name.strip().lower()
    if key in CLASS_DISPLAY_INFO:
        return CLASS_DISPLAY_INFO[key]
    return {
        "label": raw_class_name,
        "priority": "Specialist Review",
        "description": "Predicted category from loaded model checkpoint.",
    }


@st.cache_resource(show_spinner=False)
def _load_cached_checkpoint(checkpoint_path_str: str) -> tuple[Any, dict[str, Any]]:
    """Load and cache a model checkpoint across Streamlit reruns."""
    return load_checkpoint(checkpoint_path_str)


@st.cache_resource(show_spinner=False)
def _load_uploaded_checkpoint(file_bytes: bytes, file_name: str) -> tuple[Any, dict[str, Any]]:
    """Load and cache an uploaded ``.pth`` checkpoint from memory."""
    suffix = Path(file_name).suffix or ".pth"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)
    try:
        return load_checkpoint(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    """Render the Streamlit web application."""
    st.set_page_config(
        page_title="Brain Tumor MRI Screening Assistant",
        layout="wide",
    )

    st.title("Brain Tumor MRI Screening Assistant")
    st.caption(
        "Deep Learning decision-support prototype for brain MRI triage and visual explainability (Grad-CAM)."
    )

    st.warning(
        "Medical Disclaimer: This application is an educational decision-support prototype "
        "trained on public MRI datasets. It is NOT a certified medical device and must NOT be "
        "used as a substitute for professional radiological diagnosis."
    )

    device_label = (
        f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
    )

    with st.sidebar:
        st.header("Model & Controls")
        st.text(f"Compute Device: {device_label}")

        local_checkpoints = discover_checkpoints()
        selected_ckpt_path: Path | None = None
        if local_checkpoints:
            ckpt_labels = [p.name for p in local_checkpoints]
            chosen_name = st.selectbox("Select Checkpoint (models/)", ckpt_labels)
            selected_ckpt_path = local_checkpoints[ckpt_labels.index(chosen_name)]
        else:
            st.info("No .pth checkpoints found in models/. Upload one below or preview preprocessing.")

        uploaded_ckpt = st.file_uploader(
            "Or upload a .pth checkpoint",
            type=["pth"],
            help="Upload a checkpoint exported from train_colab.ipynb or train_resnet50_colab.ipynb.",
        )

        st.divider()
        st.subheader("Preprocessing & Explainability")
        use_brain_crop = st.checkbox("Apply Brain Cropping", value=True)
        enable_gradcam = st.checkbox("Enable Grad-CAM Heatmap", value=True)
        alpha = st.slider(
            "Heatmap Opacity (alpha)",
            min_value=0.1,
            max_value=0.8,
            value=0.4,
            step=0.05,
            disabled=not enable_gradcam,
        )

    model = None
    metadata: dict[str, Any] = {}
    load_error: str | None = None

    if uploaded_ckpt is not None:
        try:
            model, metadata = _load_uploaded_checkpoint(
                uploaded_ckpt.getvalue(), uploaded_ckpt.name
            )
        except Exception as exc:
            load_error = f"Failed to load uploaded checkpoint: {exc}"
    elif selected_ckpt_path is not None:
        try:
            model, metadata = _load_cached_checkpoint(str(selected_ckpt_path))
        except Exception as exc:
            load_error = f"Failed to load checkpoint '{selected_ckpt_path.name}': {exc}"

    with st.sidebar:
        if load_error:
            st.error(load_error)
        elif model is not None:
            st.divider()
            st.subheader("Loaded Model Info")
            st.write(f"Architecture: `{metadata.get('model_name', 'unknown')}`")
            st.write(f"Input Size: `{metadata.get('img_size', 224)}x{metadata.get('img_size', 224)}`")
            best_val_acc = metadata.get("best_val_acc")
            if isinstance(best_val_acc, (int, float)):
                st.write(f"Best Val Accuracy: `{best_val_acc:.2%}`")
            st.write(f"Classes: `{', '.join(metadata.get('class_names', []))}`")

    if model is None:
        st.info(
            "No trained model checkpoint is currently loaded. To run full tumor classification "
            "and Grad-CAM, place trained `.pth` files (e.g., `resnet50_best.pth`, "
            "`efficientnet_b0_best.pth`) into the `models/` directory or upload one in the sidebar. "
            "You can still upload an MRI image below to preview the brain-cropping preprocessing."
        )

    st.subheader("1. Upload or Select an MRI Scan")
    col_upload, col_sample = st.columns([2, 1])

    with col_upload:
        uploaded_img = st.file_uploader(
            "Upload Brain MRI Image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )

    sample_images = discover_sample_images()
    chosen_sample_path: Path | None = None
    with col_sample:
        if sample_images:
            sample_labels = ["None"] + [str(p.relative_to(SAMPLES_DIR)) for p in sample_images]
            selected_sample = st.selectbox("Or pick a sample (data/samples/)", sample_labels)
            if selected_sample != "None":
                chosen_sample_path = SAMPLES_DIR / selected_sample
        else:
            st.caption("Tip: put sample test images into `data/samples/` for quick demo selection.")

    pil_image: Image.Image | None = None
    image_source_name = ""
    if uploaded_img is not None:
        pil_image = Image.open(io.BytesIO(uploaded_img.getvalue())).convert("RGB")
        image_source_name = uploaded_img.name
    elif chosen_sample_path is not None:
        with Image.open(chosen_sample_path) as img:
            pil_image = img.convert("RGB")
        image_source_name = chosen_sample_path.name

    if pil_image is not None:
        st.subheader(f"2. Visual Analysis ({image_source_name})")

        if model is None:
            cropped_preview = crop_brain(pil_image) if use_brain_crop else pil_image.copy()
            c1, c2 = st.columns(2)
            with c1:
                st.image(pil_image, caption="Original MRI", use_container_width=True)
            with c2:
                caption = "Cropped MRI (Brain Border Removed)" if use_brain_crop else "Unmodified MRI"
                st.image(cropped_preview, caption=caption, use_container_width=True)
        else:
            class_names = list(metadata.get("class_names", ["glioma", "meningioma", "notumor", "pituitary"]))
            img_size = int(metadata.get("img_size", 224))

            start_t = time.perf_counter()
            result = predict_image(
                image=pil_image,
                model=model,
                class_names=class_names,
                img_size=img_size,
                use_brain_crop=use_brain_crop,
                return_gradcam=enable_gradcam,
                alpha=alpha,
            )
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(pil_image, caption="Original MRI", use_container_width=True)
            with c2:
                crop_cap = "Cropped MRI" if use_brain_crop else "Preprocessed MRI (No Crop)"
                st.image(result["cropped_image"], caption=crop_cap, use_container_width=True)
            with c3:
                if enable_gradcam and result["overlay_image"] is not None:
                    st.image(
                        result["overlay_image"],
                        caption="Grad-CAM Attention Overlay",
                        use_container_width=True,
                    )
                else:
                    st.info("Grad-CAM is disabled in the sidebar.")

            st.subheader("3. Screening Result")
            info = format_class_metadata(result["predicted_class"])

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Category", info["label"])
            m2.metric("Model Confidence", f"{result['confidence']:.1%}")
            m3.metric("Inference Time", f"{elapsed_ms:.1f} ms")

            if result["predicted_class"].lower() == "notumor":
                st.success(f"Triage Status: {info['priority']} - {info['description']}")
            else:
                st.error(f"Triage Status: {info['priority']} - {info['description']}")

            st.subheader("4. Class Probability Distribution")
            prob_rows = [
                {
                    "Category": format_class_metadata(cls)["label"],
                    "Probability": float(prob),
                }
                for cls, prob in result["probabilities"].items()
            ]
            prob_df = pd.DataFrame(prob_rows).sort_values("Probability", ascending=True)
            st.bar_chart(prob_df.set_index("Category")["Probability"], horizontal=True)

    with st.expander("Model Comparison Benchmarks", expanded=False):
        if COMPARISON_CSV.is_file():
            bench_df = pd.read_csv(COMPARISON_CSV)
            st.dataframe(bench_df, use_container_width=True)
        else:
            st.caption(
                "No benchmark table found at `reports/model_comparison.csv`. "
                "Run `python -m src.compare_models` after evaluating models to populate this view."
            )


if __name__ == "__main__":
    main()
