"""Model loading, Grad-CAM explainability, and single-image inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.train import DEFAULT_CLASS_NAMES, _torch_load, build_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resolve_device(device: str | torch.device | None, model: nn.Module | None = None) -> torch.device:
    """Resolve explicit device, model parameter device, or default CUDA/CPU."""
    if device is not None:
        return torch.device(device)
    if model is not None:
        first_param = next(model.parameters(), None)
        if first_param is not None:
            return first_param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint saved by ``src.train`` and return ``(model, metadata)``."""
    resolved_device = _resolve_device(device)
    checkpoint = _torch_load(checkpoint_path, map_location=resolved_device)

    model_name = str(checkpoint.get("model_name", "custom_cnn"))
    class_names = list(checkpoint.get("class_names", DEFAULT_CLASS_NAMES))
    num_classes = int(checkpoint.get("num_classes", len(class_names)))

    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(resolved_device)
    model.eval()

    metadata: dict[str, Any] = {
        key: value for key, value in checkpoint.items() if key != "model_state_dict"
    }
    metadata.setdefault("model_name", model_name)
    metadata.setdefault("num_classes", num_classes)
    metadata.setdefault("class_names", class_names)
    metadata.setdefault("img_size", 224)
    return model, metadata


def find_target_layer(model: nn.Module) -> nn.Module:
    """Return the last ``nn.Conv2d`` layer in a model for Grad-CAM."""
    target_layer: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module
    if target_layer is None:
        raise ValueError("No nn.Conv2d layer found in model for Grad-CAM.")
    return target_layer


def _apply_jet_colormap_numpy(heatmap: np.ndarray) -> np.ndarray:
    """Pure-NumPy JET colormap approximation returning RGB uint8 array."""
    h = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.uint8(np.round(rgb * 255.0))


def _resize_heatmap(heatmap: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a 2D float32 heatmap to ``(height, width)``."""
    if heatmap.shape == (height, width):
        return heatmap.astype(np.float32)

    try:
        import cv2

        return cv2.resize(
            heatmap.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
    except ImportError:
        pil_map = Image.fromarray(np.clip(heatmap, 0.0, 1.0).astype(np.float32), mode="F")
        resized = pil_map.resize((width, height), resample=Image.BILINEAR)
        return np.asarray(resized, dtype=np.float32)


def overlay_heatmap(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> Image.Image:
    """Overlay a ``[0, 1]`` 2D Grad-CAM heatmap onto an RGB PIL image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")

    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    resized_map = np.clip(_resize_heatmap(np.asarray(heatmap, dtype=np.float32), width, height), 0.0, 1.0)

    try:
        import cv2

        heatmap_uint8 = np.uint8(np.round(resized_map * 255.0))
        colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        try:
            import matplotlib.cm as cm

            colored_rgb = np.uint8(np.round(cm.get_cmap("jet")(resized_map)[..., :3] * 255.0))
        except ImportError:
            colored_rgb = _apply_jet_colormap_numpy(resized_map)

    base_np = np.asarray(rgb_image, dtype=np.float32)
    blended = (1.0 - alpha) * base_np + alpha * colored_rgb.astype(np.float32)
    return Image.fromarray(np.clip(np.round(blended), 0, 255).astype(np.uint8), mode="RGB")


class GradCAM:
    """Pure-PyTorch Grad-CAM using forward activation and backward gradient hooks."""

    overlay_heatmap = staticmethod(overlay_heatmap)

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else find_target_layer(model)

    def generate_with_logits(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
        output_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Compute normalized ``[0, 1]`` Grad-CAM heatmap and detached logits."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                f"GradCAM expects a single image tensor of shape (1, C, H, W), got {tuple(input_tensor.shape)}."
            )

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def forward_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            activations.append(output.detach())

        def backward_hook(
            _module: nn.Module,
            _grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_output and grad_output[0] is not None:
                gradients.append(grad_output[0].detach())

        fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

        try:
            with torch.enable_grad():
                x = input_tensor.detach().clone().requires_grad_(True)
                self.model.zero_grad(set_to_none=True)
                logits = self.model(x)
                target_idx = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
                score = logits[0, target_idx]
                score.backward()
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)

        if not activations or not gradients:
            raise RuntimeError("GradCAM hooks failed to capture activations or gradients.")

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))

        target_hw = output_size if output_size is not None else (int(input_tensor.shape[2]), int(input_tensor.shape[3]))
        cam = F.interpolate(cam, size=target_hw, mode="bilinear", align_corners=False)

        cam_np = cam.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        cam_np = np.clip(cam_np, 0.0, 1.0).astype(np.float32)
        return cam_np, logits.detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
        output_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Compute a normalized ``[0, 1]`` 2D Grad-CAM heatmap."""
        heatmap, _ = self.generate_with_logits(
            input_tensor,
            class_idx=class_idx,
            output_size=output_size,
        )
        return heatmap

    def __call__(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
        output_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        return self.generate(input_tensor, class_idx=class_idx, output_size=output_size)


def _crop_with_preprocessing(image: Image.Image) -> Image.Image:
    """Crop black MRI borders using ``src.preprocessing.crop_brain`` when available."""
    try:
        from src.preprocessing import crop_brain

        return crop_brain(image)
    except ImportError:
        return image.copy()


def _preprocess_for_model(cropped_image: Image.Image, img_size: int) -> torch.Tensor:
    """Convert a cropped RGB PIL image into a normalized ``(1, 3, H, W)`` tensor."""
    try:
        from src.preprocessing import get_eval_transforms

        transform = get_eval_transforms(img_size=img_size, use_brain_crop=False)
        tensor = transform(cropped_image)
        return tensor.unsqueeze(0)
    except ImportError:
        try:
            from src.preprocessing import IMAGENET_MEAN as mean_vals
            from src.preprocessing import IMAGENET_STD as std_vals
        except ImportError:
            mean_vals = IMAGENET_MEAN
            std_vals = IMAGENET_STD

        resized = cropped_image.convert("RGB").resize((img_size, img_size), resample=Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray(mean_vals, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(std_vals, dtype=np.float32).reshape(1, 1, 3)
        normalized = (arr - mean) / std
        chw = np.transpose(normalized, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)


def predict_image(
    image: str | Path | Image.Image,
    model: nn.Module,
    class_names: list[str],
    img_size: int = 224,
    device: str | torch.device | None = None,
    use_brain_crop: bool = True,
    return_gradcam: bool = True,
    target_layer: nn.Module | None = None,
    alpha: float = 0.4,
) -> dict[str, Any]:
    """Run MRI tumor prediction and optional Grad-CAM explainability on one image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            pil_image = img.convert("RGB")
    else:
        pil_image = image.convert("RGB")

    cropped_image = _crop_with_preprocessing(pil_image) if use_brain_crop else pil_image.copy()
    resolved_device = _resolve_device(device, model=model)
    model = model.to(resolved_device)
    model.eval()

    input_tensor = _preprocess_for_model(cropped_image, img_size=img_size).to(resolved_device)

    heatmap: np.ndarray | None = None
    overlay_image: Image.Image | None = None

    if return_gradcam:
        cam = GradCAM(model, target_layer=target_layer)
        heatmap, logits = cam.generate_with_logits(
            input_tensor,
            output_size=(cropped_image.height, cropped_image.width),
        )
        overlay_image = overlay_heatmap(cropped_image, heatmap, alpha=alpha)
    else:
        with torch.no_grad():
            logits = model(input_tensor)

    probs = torch.softmax(logits[0], dim=0).detach().cpu().numpy().astype(float)
    if len(class_names) != len(probs):
        raise ValueError(
            f"len(class_names)={len(class_names)} does not match model output size {len(probs)}."
        )

    predicted_idx = int(np.argmax(probs))
    predicted_class = str(class_names[predicted_idx])
    confidence = float(probs[predicted_idx])
    probabilities = {str(name): float(prob) for name, prob in zip(class_names, probs)}

    return {
        "predicted_class": predicted_class,
        "predicted_idx": predicted_idx,
        "confidence": confidence,
        "probabilities": probabilities,
        "cropped_image": cropped_image,
        "heatmap": heatmap,
        "overlay_image": overlay_image,
    }
