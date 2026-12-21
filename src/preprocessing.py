"""Image preprocessing and torchvision transform pipelines for Brain Tumor MRI."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - exercised via fallback tests
    cv2 = None  # type: ignore[assignment]

try:
    from torchvision import transforms
except ImportError:  # pragma: no cover
    transforms = None  # type: ignore[assignment]

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _to_rgb_pil(image: Image.Image | np.ndarray) -> Image.Image:
    """Convert a PIL Image or NumPy array into an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]

        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(arr.max()) if arr.size > 0 else 0.0
            if max_val <= 1.0:
                arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 2:
            return Image.fromarray(arr, mode="L").convert("RGB")
        if arr.ndim == 3 and arr.shape[2] == 3:
            return Image.fromarray(arr, mode="RGB")
        if arr.ndim == 3 and arr.shape[2] == 4:
            return Image.fromarray(arr, mode="RGBA").convert("RGB")
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    raise TypeError(f"Expected PIL.Image.Image or np.ndarray, got {type(image).__name__}")


def _gaussian_blur_5x5_numpy(gray: np.ndarray) -> np.ndarray:
    """Apply a separable 5x5 Gaussian blur in pure NumPy."""
    h, w = gray.shape
    if h < 5 or w < 5:
        return gray.astype(np.float32, copy=False)

    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    src = gray.astype(np.float32, copy=False)

    padded_x = np.pad(src, ((0, 0), (2, 2)), mode="edge")
    horiz = (
        kernel[0] * padded_x[:, :-4]
        + kernel[1] * padded_x[:, 1:-3]
        + kernel[2] * padded_x[:, 2:-2]
        + kernel[3] * padded_x[:, 3:-1]
        + kernel[4] * padded_x[:, 4:]
    )

    padded_y = np.pad(horiz, ((2, 2), (0, 0)), mode="edge")
    blurred = (
        kernel[0] * padded_y[:-4, :]
        + kernel[1] * padded_y[1:-3, :]
        + kernel[2] * padded_y[2:-2, :]
        + kernel[3] * padded_y[3:-1, :]
        + kernel[4] * padded_y[4:, :]
    )
    return blurred


def _binary_erode_numpy(mask: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Apply 3x3 binary erosion in pure NumPy."""
    out = mask.astype(bool, copy=True)
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[:-2, :-2]
            & padded[:-2, 1:-1]
            & padded[:-2, 2:]
            & padded[1:-1, :-2]
            & padded[1:-1, 1:-1]
            & padded[1:-1, 2:]
            & padded[2:, :-2]
            & padded[2:, 1:-1]
            & padded[2:, 2:]
        )
    return out


def _binary_dilate_numpy(mask: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Apply 3x3 binary dilation in pure NumPy."""
    out = mask.astype(bool, copy=True)
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[:-2, :-2]
            | padded[:-2, 1:-1]
            | padded[:-2, 2:]
            | padded[1:-1, :-2]
            | padded[1:-1, 1:-1]
            | padded[1:-1, 2:]
            | padded[2:, :-2]
            | padded[2:, 1:-1]
            | padded[2:, 2:]
        )
    return out


def _find_brain_bbox_cv2(np_rgb: np.ndarray, threshold: int) -> tuple[int, int, int, int] | None:
    """Locate the largest external brain contour bounding box using OpenCV."""
    gray = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, int(threshold), 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours_result = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = contours_result[0] if len(contours_result) == 2 else contours_result[1]
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) <= 0:
        return None

    x, y, w, h = cv2.boundingRect(largest)
    return int(x), int(y), int(w), int(h)


def _find_brain_bbox_numpy(np_rgb: np.ndarray, threshold: int) -> tuple[int, int, int, int] | None:
    """Pure-NumPy fallback to locate the foreground brain bounding box."""
    gray = (
        0.299 * np_rgb[:, :, 0].astype(np.float32)
        + 0.587 * np_rgb[:, :, 1].astype(np.float32)
        + 0.114 * np_rgb[:, :, 2].astype(np.float32)
    )
    blurred = _gaussian_blur_5x5_numpy(gray)
    mask = blurred > float(threshold)
    mask = _binary_erode_numpy(mask, iterations=2)
    mask = _binary_dilate_numpy(mask, iterations=2)

    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return None

    x = int(xs.min())
    y = int(ys.min())
    w = int(xs.max()) - x + 1
    h = int(ys.max()) - y + 1
    return x, y, w, h


def crop_brain(
    image: Image.Image | np.ndarray,
    threshold: int = 45,
    margin: int = 0,
) -> Image.Image:
    """Remove black borders around an MRI brain scan.

    Uses grayscale conversion, Gaussian blur, binary thresholding, morphological
    erode/dilate, and the largest external contour bounding box (via OpenCV when
    available, or a pure-NumPy fallback otherwise). Returns the original RGB
    ``PIL.Image`` unchanged if no valid contour is found or if the resulting crop
    would be degenerate.
    """
    rgb_image = _to_rgb_pil(image)
    width, height = rgb_image.size
    if width == 0 or height == 0:
        return rgb_image

    np_rgb = np.asarray(rgb_image)
    bbox = (
        _find_brain_bbox_cv2(np_rgb, threshold)
        if cv2 is not None
        else _find_brain_bbox_numpy(np_rgb, threshold)
    )
    if bbox is None:
        return rgb_image

    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return rgb_image

    pad = max(0, int(margin))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(width, x + w + pad)
    y2 = min(height, y + h + pad)

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w <= 0 or crop_h <= 0:
        return rgb_image
    if (width > 2 and crop_w < 2) or (height > 2 and crop_h < 2):
        return rgb_image

    return rgb_image.crop((x1, y1, x2, y2))


class BrainCropTransform:
    """Torchvision-compatible callable transform wrapping ``crop_brain``."""

    def __init__(self, threshold: int = 45, margin: int = 0) -> None:
        self.threshold = threshold
        self.margin = margin

    def __call__(self, image: Image.Image | np.ndarray) -> Image.Image:
        return crop_brain(image, threshold=self.threshold, margin=self.margin)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(threshold={self.threshold}, margin={self.margin})"


def _require_torchvision() -> Any:
    if transforms is None:
        raise ImportError(
            "torchvision is required to build transform pipelines. "
            "Install it via `pip install torchvision`."
        )
    return transforms


def get_train_transforms(
    img_size: int = 224,
    use_brain_crop: bool = True,
) -> Any:
    """Build the training transform pipeline with MRI-safe augmentations."""
    tv_transforms = _require_torchvision()
    steps: list[Any] = []
    if use_brain_crop:
        steps.append(BrainCropTransform())
    steps.extend(
        [
            tv_transforms.Resize((img_size, img_size)),
            tv_transforms.RandomHorizontalFlip(p=0.5),
            tv_transforms.RandomRotation(degrees=15),
            tv_transforms.ColorJitter(brightness=0.15, contrast=0.15),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return tv_transforms.Compose(steps)


def get_eval_transforms(
    img_size: int = 224,
    use_brain_crop: bool = True,
) -> Any:
    """Build the deterministic evaluation/inference transform pipeline."""
    tv_transforms = _require_torchvision()
    steps: list[Any] = []
    if use_brain_crop:
        steps.append(BrainCropTransform())
    steps.extend(
        [
            tv_transforms.Resize((img_size, img_size)),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return tv_transforms.Compose(steps)
