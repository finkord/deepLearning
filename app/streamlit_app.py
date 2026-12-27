"""Interactive Streamlit prototype for Brain Tumor MRI screening and Grad-CAM explainability."""

from __future__ import annotations

import hashlib
import io
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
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

RELEASE_BASE_URL = "https://github.com/finkord/deepLearning/releases/download/v0.1-models"
RELEASE_CHECKPOINTS: dict[str, dict[str, str]] = {
    "efficientnet_b0_best.pth": {
        "label": "EfficientNet-B0 · Recommended (15.6 MB)",
        "url": f"{RELEASE_BASE_URL}/efficientnet_b0_best.pth",
    },
    "resnet50_best.pth": {
        "label": "ResNet50 · Highest Accuracy (90.0 MB)",
        "url": f"{RELEASE_BASE_URL}/resnet50_best.pth",
    },
    "vit_b_16_best.pth": {
        "label": "ViT-B/16 · Heavyweight (327.4 MB)",
        "url": f"{RELEASE_BASE_URL}/vit_b_16_best.pth",
    },
    "custom_cnn_best.pth": {
        "label": "Custom CNN · Baseline (1.5 MB)",
        "url": f"{RELEASE_BASE_URL}/custom_cnn_best.pth",
    },
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_BATCH_IMAGES = 200
MAX_SINGLE_IMAGE_BYTES = 25 * 1024 * 1024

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


def ensure_release_checkpoint(filename: str, models_dir: Path = MODELS_DIR) -> Path:
    """Download a pretrained checkpoint from GitHub Releases into ``models_dir`` if missing."""
    target_path = models_dir / filename
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    if filename not in RELEASE_CHECKPOINTS:
        raise ValueError(f"Unknown release checkpoint: {filename}")

    models_dir.mkdir(parents=True, exist_ok=True)
    url = RELEASE_CHECKPOINTS[filename]["url"]
    tmp_path = models_dir / f".{filename}.downloading"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "NeuroScan-AI-Streamlit/1.0"})
        with urllib.request.urlopen(req, timeout=180) as response, tmp_path.open("wb") as out_f:
            shutil.copyfileobj(response, out_f)
        tmp_path.replace(target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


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


def _deduplicate_name(name: str, seen: dict[str, int]) -> str:
    """Ensure unique display names across uploaded files and archives."""
    count = seen.get(name, 0) + 1
    seen[name] = count
    if count == 1:
        return name
    p = PurePosixPath(name)
    parent_prefix = "" if str(p.parent) in ("", ".") else f"{p.parent}/"
    return f"{parent_prefix}{p.stem} ({count}){p.suffix}"


def extract_images_from_zip(
    zip_bytes: bytes,
    max_files: int = MAX_BATCH_IMAGES,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Safely extract supported MRI image files from an in-memory ``.zip`` archive."""
    entries: list[tuple[str, bytes]] = []
    warnings: list[str] = []

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            infos = sorted(zf.infolist(), key=lambda info: info.filename.lower())
            for info in infos:
                if info.is_dir():
                    continue
                posix_path = PurePosixPath(info.filename)
                if any(part == "__MACOSX" or part.startswith(".") for part in posix_path.parts):
                    continue
                if posix_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if info.file_size > MAX_SINGLE_IMAGE_BYTES:
                    warnings.append(f"Skipped '{info.filename}' (exceeds 25 MB limit).")
                    continue
                if len(entries) >= max_files:
                    warnings.append(f"Reached batch limit of {max_files} images; remaining files skipped.")
                    break
                entries.append((info.filename, zf.read(info)))
    except zipfile.BadZipFile:
        warnings.append("Uploaded ZIP archive is invalid or corrupted.")

    return entries, warnings


def collect_uploaded_images(
    uploaded_files: list[Any],
    max_files: int = MAX_BATCH_IMAGES,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Collect image payloads from multi-file uploads (individual images and/or ``.zip`` folders)."""
    entries: list[tuple[str, bytes]] = []
    warnings: list[str] = []
    seen: dict[str, int] = {}

    for uploaded in uploaded_files:
        raw_bytes = uploaded.getvalue()
        name = str(uploaded.name)
        posix_path = PurePosixPath(name.replace("\\", "/"))
        if any(part == "__MACOSX" or part.startswith(".") for part in posix_path.parts):
            continue
        suffix = posix_path.suffix.lower()

        if suffix == ".zip":
            remaining = max(0, max_files - len(entries))
            if remaining == 0:
                warnings.append(f"Reached batch limit of {max_files} images; skipped '{name}'.")
                break
            zip_entries, zip_warnings = extract_images_from_zip(raw_bytes, max_files=remaining)
            warnings.extend(zip_warnings)
            for inner_name, inner_bytes in zip_entries:
                entries.append((_deduplicate_name(inner_name, seen), inner_bytes))
        elif suffix in IMAGE_EXTENSIONS:
            if len(entries) >= max_files:
                warnings.append(f"Reached batch limit of {max_files} images; remaining files skipped.")
                break
            if len(raw_bytes) > MAX_SINGLE_IMAGE_BYTES:
                warnings.append(f"Skipped '{name}' (exceeds 25 MB limit).")
                continue
            entries.append((_deduplicate_name(name, seen), raw_bytes))
        else:
            warnings.append(f"Skipped unsupported file '{name}'.")

    return entries, warnings


def load_images_from_directory(
    dir_path: str | Path,
    max_files: int = MAX_BATCH_IMAGES,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Load supported MRI images recursively from a local directory path."""
    root = Path(dir_path).expanduser()
    if not root.exists():
        return [], [f"Folder does not exist: '{root}'."]
    if not root.is_dir():
        return [], [f"Path is not a folder: '{root}'."]

    image_paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        return [], [f"No supported MRI images found inside '{root}'."]

    entries: list[tuple[str, bytes]] = []
    warnings: list[str] = []
    for path in image_paths:
        if len(entries) >= max_files:
            warnings.append(
                f"Reached batch limit of {max_files} images (found {len(image_paths)} total)."
            )
            break
        rel_name = path.relative_to(root).as_posix()
        if path.stat().st_size > MAX_SINGLE_IMAGE_BYTES:
            warnings.append(f"Skipped '{rel_name}' (exceeds 25 MB limit).")
            continue
        entries.append((rel_name, path.read_bytes()))

    return entries, warnings


def _decode_rgb_image(raw_bytes: bytes) -> Image.Image:
    """Decode raw image bytes into an RGB PIL image."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return img.convert("RGB")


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


def _inject_custom_css() -> None:
    """Apply clean, healthcare-grade styling that works cleanly in both light and dark themes."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.4rem;
                padding-bottom: 2.5rem;
                max-width: 1180px;
            }
            .ns-hero {
                background: linear-gradient(125deg, #062633 0%, #0D5B66 65%, #0F8A86 100%);
                border-radius: 14px;
                padding: 1.5rem 1.85rem;
                margin-bottom: 1.15rem;
                color: #ffffff;
            }
            .ns-hero-kicker {
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.11em;
                text-transform: uppercase;
                color: #5EEAD4;
                margin-bottom: 0.3rem;
            }
            .ns-hero-title {
                font-size: 1.95rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                line-height: 1.15;
                margin: 0 0 0.35rem 0;
                color: #ffffff;
            }
            .ns-hero-sub {
                font-size: 0.96rem;
                color: #CCFBF1;
                margin: 0;
            }
            .ns-disclaimer {
                font-size: 0.82rem;
                padding: 0.6rem 0.95rem;
                border-radius: 10px;
                border: 1px solid rgba(15, 138, 134, 0.28);
                background: rgba(15, 138, 134, 0.08);
                margin-bottom: 1.35rem;
                line-height: 1.45;
            }
            .ns-triage-high {
                border-left: 4px solid #EF4444;
                background: rgba(239, 68, 68, 0.10);
                padding: 0.9rem 1.1rem;
                border-radius: 10px;
                margin: 0.75rem 0 1.25rem 0;
            }
            .ns-triage-routine {
                border-left: 4px solid #10B981;
                background: rgba(16, 185, 129, 0.10);
                padding: 0.9rem 1.1rem;
                border-radius: 10px;
                margin: 0.75rem 0 1.25rem 0;
            }
            .ns-triage-title {
                font-weight: 700;
                font-size: 0.96rem;
                margin-bottom: 0.2rem;
            }
            .ns-triage-desc {
                font-size: 0.88rem;
                opacity: 0.92;
                margin: 0;
            }
            [data-testid="stMetric"] {
                border: 1px solid rgba(128, 128, 128, 0.22);
                border-radius: 10px;
                padding: 0.85rem 1rem;
                background: rgba(128, 128, 128, 0.04);
            }
            [data-testid="stFileUploader"] section {
                border-radius: 12px;
            }
            .ns-section-label {
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.09em;
                text-transform: uppercase;
                color: #0F8A86;
                margin-bottom: 0.15rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_single_scan_analysis(
    pil_image: Image.Image,
    image_source_name: str,
    model: Any | None,
    metadata: dict[str, Any],
    use_brain_crop: bool,
    enable_gradcam: bool,
    alpha: float,
    section_prefix: str = "2",
) -> None:
    """Render visual analysis, triage metrics, and probability distribution for one MRI scan."""
    st.markdown(f'<div class="ns-section-label">Visual Analysis</div>', unsafe_allow_html=True)
    st.subheader(f"{image_source_name}")

    if model is None:
        cropped_preview = crop_brain(pil_image) if use_brain_crop else pil_image.copy()
        c1, c2 = st.columns(2)
        with c1:
            st.image(pil_image, caption="Original MRI", use_container_width=True)
        with c2:
            caption = "Cropped MRI (Brain Border Removed)" if use_brain_crop else "Unmodified MRI"
            st.image(cropped_preview, caption=caption, use_container_width=True)
        return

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

    info = format_class_metadata(result["predicted_class"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Category", info["label"])
    m2.metric("Model Confidence", f"{result['confidence']:.1%}")
    m3.metric("Inference Time", f"{elapsed_ms:.1f} ms")

    if result["predicted_class"].lower() == "notumor":
        st.markdown(
            f"""
            <div class="ns-triage-routine">
                <div class="ns-triage-title">Triage Status: {info['priority']}</div>
                <p class="ns-triage-desc">{info['description']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="ns-triage-high">
                <div class="ns-triage-title">Triage Status: {info['priority']}</div>
                <p class="ns-triage-desc">{info['description']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(pil_image, caption="Original MRI", use_container_width=True)
    with c2:
        crop_cap = "Brain-Cropped MRI" if use_brain_crop else "Unmodified MRI"
        st.image(result["cropped_image"], caption=crop_cap, use_container_width=True)
    with c3:
        if enable_gradcam and result["overlay_image"] is not None:
            st.image(
                result["overlay_image"],
                caption="Grad-CAM Attention Overlay",
                use_container_width=True,
            )
        else:
            st.info("Grad-CAM overlay is turned off in the sidebar.")

    if enable_gradcam and result["overlay_image"] is not None:
        st.markdown(
            """
            <div style="margin-top: 0.4rem; margin-bottom: 1.1rem; padding: 0.75rem 1rem; border-radius: 10px; border: 1px solid rgba(128, 128, 128, 0.25);">
                <div style="font-size: 0.82rem; font-weight: 700; margin-bottom: 0.45rem;">
                    Grad-CAM Attention Intensity
                </div>
                <div style="height: 9px; border-radius: 999px; background: linear-gradient(90deg, #00008f 0%, #0066ff 25%, #00e6a8 50%, #ffdd00 75%, #ff1e00 100%); margin-bottom: 0.5rem;"></div>
                <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.5rem; font-size: 0.79rem;">
                    <span><strong style="color: #3b82f6;">Blue</strong> — Low attention</span>
                    <span><strong style="color: #10b981;">Cyan / Green</strong> — Mild context</span>
                    <span><strong style="color: #f59e0b;">Yellow / Orange</strong> — Moderate attention</span>
                    <span><strong style="color: #ef4444;">Red</strong> — High attention (key region)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="ns-section-label">Confidence Breakdown</div>', unsafe_allow_html=True)
    prob_rows = [
        {
            "Category": format_class_metadata(cls)["label"],
            "Probability": float(prob),
        }
        for cls, prob in result["probabilities"].items()
    ]
    prob_df = pd.DataFrame(prob_rows).sort_values("Probability", ascending=True)
    st.bar_chart(prob_df.set_index("Category")["Probability"], horizontal=True)


def _build_batch_cache_key(
    image_entries: list[tuple[str, bytes]],
    checkpoint_id: str,
    use_brain_crop: bool,
) -> tuple[Any, ...]:
    """Build a deterministic cache key so UI widget changes do not rerun batch inference."""
    file_sig = tuple(
        (name, len(raw_bytes), hashlib.sha1(raw_bytes).hexdigest())
        for name, raw_bytes in image_entries
    )
    return (checkpoint_id, bool(use_brain_crop), file_sig)


def _render_batch_analysis(
    image_entries: list[tuple[str, bytes]],
    model: Any | None,
    metadata: dict[str, Any],
    checkpoint_id: str,
    use_brain_crop: bool,
    enable_gradcam: bool,
    alpha: float,
) -> None:
    """Run batch triage across multiple MRI images and provide an interactive Grad-CAM inspector."""
    st.subheader(f"2. Batch Screening Results ({len(image_entries)} scans)")
    raw_lookup = dict(image_entries)

    if model is None:
        st.info(
            "Load a model checkpoint in the sidebar to run batch classification. "
            "Below you can still preview Brain Cropping on any uploaded scan."
        )
        selected_name = st.selectbox(
            "Select an image to preview preprocessing",
            [name for name, _ in image_entries],
        )
        try:
            pil_img = _decode_rgb_image(raw_lookup[selected_name])
        except Exception as exc:
            st.error(f"Could not decode '{selected_name}': {exc}")
            return
        _render_single_scan_analysis(
            pil_image=pil_img,
            image_source_name=selected_name,
            model=None,
            metadata=metadata,
            use_brain_crop=use_brain_crop,
            enable_gradcam=False,
            alpha=alpha,
            section_prefix="3",
        )
        return

    class_names = list(metadata.get("class_names", ["glioma", "meningioma", "notumor", "pituitary"]))
    img_size = int(metadata.get("img_size", 224))
    cache_key = _build_batch_cache_key(image_entries, checkpoint_id, use_brain_crop)
    cached = st.session_state.get("batch_screening_cache")

    if cached is not None and cached.get("key") == cache_key:
        rows = cached["rows"]
        failed_files = cached["failed_files"]
    else:
        rows = []
        failed_files = []

        progress = st.progress(0.0, text="Running batch MRI screening...")
        total = len(image_entries)
        for idx, (name, raw_bytes) in enumerate(image_entries, start=1):
            try:
                pil_img = _decode_rgb_image(raw_bytes)
            except Exception as exc:
                failed_files.append(f"{name}: {exc}")
                progress.progress(idx / total, text=f"Processed {idx}/{total} scans...")
                continue

            start_t = time.perf_counter()
            res = predict_image(
                image=pil_img,
                model=model,
                class_names=class_names,
                img_size=img_size,
                use_brain_crop=use_brain_crop,
                return_gradcam=False,
            )
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            info = format_class_metadata(res["predicted_class"])

            row: dict[str, Any] = {
                "File": name,
                "Raw Class": res["predicted_class"],
                "Predicted Category": info["label"],
                "Triage Priority": info["priority"],
                "Confidence (%)": round(float(res["confidence"]) * 100.0, 1),
                "Inference (ms)": round(elapsed_ms, 1),
            }
            for cls in class_names:
                row[f"P({cls})"] = round(float(res["probabilities"].get(cls, 0.0)), 4)
            rows.append(row)
            progress.progress(idx / total, text=f"Processed {idx}/{total} scans...")

        progress.empty()
        st.session_state["batch_screening_cache"] = {
            "key": cache_key,
            "rows": rows,
            "failed_files": failed_files,
        }

    if failed_files:
        st.warning(f"Could not read {len(failed_files)} file(s): " + "; ".join(failed_files[:5]))

    if not rows:
        st.error("No valid images could be decoded from the uploaded batch.")
        return

    results_df = pd.DataFrame(rows)
    results_df["_is_tumor"] = results_df["Raw Class"].str.lower() != "notumor"
    results_df = results_df.sort_values(
        by=["_is_tumor", "Confidence (%)"], ascending=[False, False]
    ).reset_index(drop=True)

    tumor_count = int(results_df["_is_tumor"].sum())
    notumor_count = int(len(results_df) - tumor_count)
    avg_ms = float(results_df["Inference (ms)"].mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Scans", len(results_df))
    k2.metric("High Priority (Tumor)", tumor_count)
    k3.metric("Routine (No Tumor)", notumor_count)
    k4.metric("Avg Latency", f"{avg_ms:.1f} ms")

    display_df = results_df.drop(columns=["Raw Class", "_is_tumor"])

    filter_options = ["All"] + sorted(display_df["Predicted Category"].unique().tolist())
    selected_filter = st.selectbox("Filter table by predicted category", filter_options)
    filtered_df = (
        display_df
        if selected_filter == "All"
        else display_df[display_df["Predicted Category"] == selected_filter]
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Confidence (%)": st.column_config.ProgressColumn(
                "Confidence (%)",
                format="%.1f%%",
                min_value=0.0,
                max_value=100.0,
            ),
        },
    )

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Batch Results (CSV)",
        data=csv_bytes,
        file_name=f"mri_batch_predictions_{metadata.get('model_name', 'model')}.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("3. Inspect Individual Scan & Grad-CAM")
    inspect_rows = filtered_df if not filtered_df.empty else display_df
    inspect_labels = [
        f"{row['File']} — {row['Predicted Category']} ({row['Confidence (%)']:.1f}%)"
        for _, row in inspect_rows.iterrows()
    ]
    inspect_files = inspect_rows["File"].tolist()
    chosen_idx = st.selectbox(
        "Choose a scan from the batch to inspect Grad-CAM",
        range(len(inspect_labels)),
        format_func=lambda i: inspect_labels[i],
    )
    chosen_file = inspect_files[chosen_idx]
    try:
        chosen_pil = _decode_rgb_image(raw_lookup[chosen_file])
    except Exception as exc:
        st.error(f"Could not decode '{chosen_file}': {exc}")
        return
    _render_single_scan_analysis(
        pil_image=chosen_pil,
        image_source_name=chosen_file,
        model=model,
        metadata=metadata,
        use_brain_crop=use_brain_crop,
        enable_gradcam=enable_gradcam,
        alpha=alpha,
        section_prefix="3.1",
    )


def main() -> None:
    """Render the Streamlit web application."""
    st.set_page_config(
        page_title="NeuroScan AI — Brain Tumor MRI Screening",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    st.markdown(
        """
        <div class="ns-hero">
            <div class="ns-hero-kicker">AI-Assisted MRI Triage Prototype</div>
            <h1 class="ns-hero-title">NeuroScan AI</h1>
            <p class="ns-hero-sub">
                Automated brain MRI screening with priority triage and transparent Grad-CAM visual explanations.
            </p>
        </div>
        <div class="ns-disclaimer">
            <strong>Medical Disclaimer:</strong> Educational decision-support prototype trained on public MRI datasets.
            Not a certified medical device and not a substitute for professional radiological diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    device_label = (
        f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
    )

    with st.sidebar:
        st.markdown("### Screening Settings")

        local_checkpoints = {p.name: p for p in discover_checkpoints()}
        ordered_names: list[str] = list(RELEASE_CHECKPOINTS.keys()) + [
            name for name in sorted(local_checkpoints.keys()) if name not in RELEASE_CHECKPOINTS
        ]

        def _format_ckpt_option(name: str) -> str:
            return RELEASE_CHECKPOINTS[name]["label"] if name in RELEASE_CHECKPOINTS else name

        chosen_name = st.radio(
            "AI Model",
            ordered_names,
            format_func=_format_ckpt_option,
            help="Switch between our 4 benchmarked deep learning architectures in one click.",
        )
        selected_ckpt_path: Path | None = local_checkpoints.get(chosen_name)
        selected_release_name: str | None = (
            chosen_name if selected_ckpt_path is None and chosen_name in RELEASE_CHECKPOINTS else None
        )

        st.divider()
        st.markdown("#### Visual Options")
        use_brain_crop = st.toggle("Automatic Brain Cropping", value=True)
        enable_gradcam = st.toggle("Grad-CAM Attention Overlay", value=True)
        alpha = st.slider(
            "Overlay Opacity",
            min_value=0.1,
            max_value=0.8,
            value=0.4,
            step=0.05,
            disabled=not enable_gradcam,
        )

    model = None
    metadata: dict[str, Any] = {}
    checkpoint_id = "none"
    load_error: str | None = None

    if selected_ckpt_path is None and selected_release_name is not None:
        try:
            with st.spinner("Preparing selected AI model..."):
                selected_ckpt_path = ensure_release_checkpoint(selected_release_name)
        except Exception as exc:
            load_error = f"Could not download model weights: {exc}"

    if selected_ckpt_path is not None and load_error is None:
        try:
            model, metadata = _load_cached_checkpoint(str(selected_ckpt_path))
            stat = selected_ckpt_path.stat()
            checkpoint_id = f"local:{selected_ckpt_path.name}:{stat.st_size}:{stat.st_mtime_ns}"
        except Exception as exc:
            load_error = f"Could not load model: {exc}"

    with st.sidebar:
        if load_error:
            st.error(load_error)
        elif model is not None:
            st.divider()
            with st.expander("Model Details", expanded=False):
                st.caption(f"Compute: **{device_label}**")
                st.caption(f"Architecture: `{metadata.get('model_name', 'unknown')}`")
                st.caption(f"Input Resolution: `{metadata.get('img_size', 224)}×{metadata.get('img_size', 224)}`")
                best_val_acc = metadata.get("best_val_acc")
                if isinstance(best_val_acc, (int, float)):
                    st.caption(f"Validation Accuracy: **{best_val_acc:.2%}**")

    if model is None:
        st.info("Select an AI model in the sidebar to begin screening.")

    st.markdown('<div class="ns-section-label">Step 1 · Input</div>', unsafe_allow_html=True)
    st.subheader("Upload Brain MRI Scan(s)")

    sample_images = discover_sample_images()
    mode_options = ["Images or ZIP", "Folder (Drag & Drop)"]
    if sample_images:
        mode_options.append("Sample Scans")

    input_mode = st.radio(
        "Upload mode",
        options=mode_options,
        horizontal=True,
        label_visibility="collapsed",
    )

    image_entries: list[tuple[str, bytes]] = []
    source_warnings: list[str] = []

    if input_mode == "Images or ZIP":
        uploaded_files = st.file_uploader(
            "Drop one or more MRI scans (JPG, PNG) or a .zip archive",
            type=["jpg", "jpeg", "png", "bmp", "webp", "zip"],
            accept_multiple_files=True,
            key="uploader_files_or_zip",
        )
        if uploaded_files:
            image_entries, source_warnings = collect_uploaded_images(uploaded_files)

    elif input_mode == "Folder (Drag & Drop)":
        try:
            folder_files = st.file_uploader(
                "Drop an entire folder of MRI scans (or click Browse to pick a folder)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files="directory",
                key="uploader_directory",
            )
        except (TypeError, ValueError):
            folder_files = st.file_uploader(
                "Select all MRI images inside a folder (Ctrl+A) or upload a .zip archive",
                type=["jpg", "jpeg", "png", "bmp", "webp", "zip"],
                accept_multiple_files=True,
                key="uploader_directory_fallback",
            )
        if folder_files:
            image_entries, source_warnings = collect_uploaded_images(folder_files)

    else:
        sample_labels = ["Select a sample scan..."] + [
            str(p.relative_to(SAMPLES_DIR)) for p in sample_images
        ]
        selected_sample = st.selectbox("Sample MRI scan", sample_labels)
        if selected_sample != "Select a sample scan...":
            chosen_path = SAMPLES_DIR / selected_sample
            image_entries = [(chosen_path.name, chosen_path.read_bytes())]

    for warning_msg in source_warnings:
        st.warning(warning_msg)

    if len(image_entries) == 1:
        st.divider()
        single_name, single_bytes = image_entries[0]
        try:
            pil_image = _decode_rgb_image(single_bytes)
        except Exception as exc:
            st.error(f"Could not decode '{single_name}': {exc}")
        else:
            _render_single_scan_analysis(
                pil_image=pil_image,
                image_source_name=single_name,
                model=model,
                metadata=metadata,
                use_brain_crop=use_brain_crop,
                enable_gradcam=enable_gradcam,
                alpha=alpha,
                section_prefix="2",
            )
    elif len(image_entries) > 1:
        st.divider()
        _render_batch_analysis(
            image_entries=image_entries,
            model=model,
            metadata=metadata,
            checkpoint_id=checkpoint_id,
            use_brain_crop=use_brain_crop,
            enable_gradcam=enable_gradcam,
            alpha=alpha,
        )

    if COMPARISON_CSV.is_file():
        st.divider()
        with st.expander("Model Comparison Benchmarks (1,600 Held-Out Test Scans)", expanded=False):
            bench_df = pd.read_csv(COMPARISON_CSV)
            st.dataframe(bench_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
