"""Training pipeline, model builder, early stopping, and CLI for Brain Tumor MRI."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

DEFAULT_CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def _resolve_default_class_names() -> list[str]:
    """Return project class names from src.dataset when available."""
    try:
        from src.dataset import CLASS_NAMES

        return list(CLASS_NAMES)
    except ImportError:
        return list(DEFAULT_CLASS_NAMES)


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _torch_load(checkpoint_path: str | Path, map_location: str | torch.device) -> dict[str, Any]:
    """Load a checkpoint safely across PyTorch 2.x versions."""
    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=map_location)


class CustomCNN(nn.Module):
    """4-block convolutional neural network baseline for MRI classification."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        channels = [(3, 32), (32, 64), (64, 128), (128, 256)]
        blocks = [self._make_conv_block(in_ch, out_ch) for in_ch, out_ch in channels]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _make_conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(model_name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """Build a classification model by name.

    Tries ``src.model.create_model`` first if available; otherwise supports
    ``"custom_cnn"``, ``"efficientnet_b0"``, ``"resnet50"``, and ``"vit_b_16"``.
    """
    try:
        from src.model import create_model  # type: ignore
    except ImportError:
        create_model = None

    if create_model is not None:
        return create_model(model_name, num_classes=num_classes, pretrained=pretrained)

    normalized = model_name.strip().lower()
    if normalized == "custom_cnn":
        return CustomCNN(num_classes=num_classes)

    if normalized == "efficientnet_b0":
        try:
            from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        except ImportError as exc:
            raise ImportError(
                "torchvision is required to build 'efficientnet_b0'. "
                "Install it with `pip install torchvision`."
            ) from exc

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        dropout_p = getattr(model.classifier[0], "p", 0.2)
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if normalized == "resnet50":
        try:
            from torchvision.models import ResNet50_Weights, resnet50
        except ImportError as exc:
            raise ImportError(
                "torchvision is required to build 'resnet50'. "
                "Install it with `pip install torchvision`."
            ) from exc

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if normalized == "vit_b_16":
        try:
            from torchvision.models import ViT_B_16_Weights, vit_b_16
        except ImportError as exc:
            raise ImportError(
                "torchvision is required to build 'vit_b_16'. "
                "Install it with `pip install torchvision`."
            ) from exc

        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        model = vit_b_16(weights=weights)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported model_name={model_name!r}. "
        "Expected 'custom_cnn', 'efficientnet_b0', 'resnet50', or 'vit_b_16'."
    )


class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = "min") -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}.")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}.")
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}.")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.counter = 0
        self._should_stop = False

    @property
    def should_stop(self) -> bool:
        return self._should_stop

    def step(self, metric: float) -> bool:
        """Update state with the latest metric and return True if it improved."""
        value = float(metric)
        if self.best_score is None:
            self.best_score = value
            self.counter = 0
            return True

        if self.mode == "min":
            improved = value < (self.best_score - self.min_delta)
        else:
            improved = value > (self.best_score + self.min_delta)

        if improved:
            self.best_score = value
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self._should_stop = True
        return False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Any | None = None,
    use_amp: bool = True,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    amp_enabled = bool(use_amp and device.type == "cuda")
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        autocast_ctx = torch.amp.autocast("cuda") if amp_enabled else nullcontext()
        with autocast_ctx:
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = outputs.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    if total == 0:
        raise ValueError("Training DataLoader yielded 0 samples.")

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> tuple[float, float]:
    """Evaluate the model on a DataLoader and return (average_loss, accuracy)."""
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        autocast_ctx = torch.amp.autocast("cuda") if amp_enabled else nullcontext()
        with autocast_ctx:
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = outputs.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    if total == 0:
        raise ValueError("Evaluation DataLoader yielded 0 samples.")

    return running_loss / total, correct / total


def _set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze backbone parameters while keeping the classifier head trainable."""
    head = None
    for attr in ("classifier", "fc", "heads", "head"):
        candidate = getattr(model, attr, None)
        if isinstance(candidate, nn.Module):
            head = candidate
            break

    if head is None:
        return

    for param in model.parameters():
        param.requires_grad = trainable
    for param in head.parameters():
        param.requires_grad = True


def _write_history_logs(log_dir: Path, summary: dict[str, Any]) -> None:
    """Persist training history and metadata to JSON and CSV files."""
    log_dir.mkdir(parents=True, exist_ok=True)
    model_name = summary["model_name"]

    json_path = log_dir / f"{model_name}_history.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    history = summary["history"]
    csv_path = log_dir / f"{model_name}_history.csv"
    fieldnames = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(len(history["epoch"])):
            writer.writerow({key: history[key][idx] for key in fieldnames})


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: str | torch.device,
    checkpoint_path: str | Path,
    patience: int = 5,
    model_name: str = "custom_cnn",
    class_names: list[str] | None = None,
    img_size: int = 224,
    use_amp: bool = True,
    log_dir: str | Path | None = None,
    freeze_backbone_epochs: int = 0,
    label_smoothing: float = 0.0,
) -> dict[str, Any]:
    """Train a model with AdamW, ReduceLROnPlateau, EarlyStopping, and checkpointing."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if freeze_backbone_epochs < 0:
        raise ValueError(
            f"freeze_backbone_epochs must be >= 0, got {freeze_backbone_epochs}."
        )
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(
            f"label_smoothing must be in [0.0, 1.0), got {label_smoothing}."
        )

    resolved_device = torch.device(device)
    model = model.to(resolved_device)

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_classes = list(class_names) if class_names is not None else _resolve_default_class_names()
    num_classes = len(resolved_classes)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, patience // 2)
    )
    early_stopping = EarlyStopping(patience=patience, min_delta=0.0, mode="min")

    amp_enabled = bool(use_amp and resolved_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    history: dict[str, list[float | int]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_epoch = 0
    best_val_loss = float("inf")
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        if freeze_backbone_epochs > 0:
            if epoch == 1:
                _set_backbone_trainable(model, False)
            elif epoch == freeze_backbone_epochs + 1:
                _set_backbone_trainable(model, True)

        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            resolved_device,
            scaler=scaler,
            use_amp=amp_enabled,
        )
        val_loss, val_acc = evaluate_epoch(
            model,
            val_loader,
            criterion,
            resolved_device,
            use_amp=amp_enabled,
        )
        scheduler.step(val_loss)

        history["epoch"].append(int(epoch))
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(current_lr)

        if early_stopping.step(val_loss):
            best_epoch = int(epoch)
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            checkpoint = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "model_name": str(model_name),
                "num_classes": int(num_classes),
                "class_names": list(resolved_classes),
                "img_size": int(img_size),
                "label_smoothing": float(label_smoothing),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "history": copy.deepcopy(history),
            }
            torch.save(checkpoint, ckpt_path)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={current_lr:.2e}"
        )

        if early_stopping.should_stop:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
            break

    # Ensure all parameters are left unfrozen cleanly after training completes.
    if freeze_backbone_epochs > 0:
        _set_backbone_trainable(model, True)

    summary: dict[str, Any] = {
        "model_name": str(model_name),
        "num_classes": int(num_classes),
        "class_names": list(resolved_classes),
        "img_size": int(img_size),
        "label_smoothing": float(label_smoothing),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "epochs_ran": len(history["epoch"]),
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }

    if log_dir is not None:
        _write_history_logs(Path(log_dir), summary)

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Train a Brain Tumor MRI classifier (CustomCNN, EfficientNet-B0, ResNet50, or ViT-B/16)."
    )
    parser.add_argument(
        "--model",
        choices=["custom_cnn", "efficientnet_b0", "resnet50", "vit_b_16"],
        default="custom_cnn",
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Root directory containing Training/ (and optional Testing/) splits.",
    )
    parser.add_argument(
        "--download-kaggle",
        action="store_true",
        help="Download the Kaggle dataset via kagglehub before training.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory where best model checkpoints are saved.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory where JSON and CSV training logs are saved.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (defaults to 1e-3 for custom_cnn, 1e-4 for vit_b_16, 3e-4 otherwise).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience.")
    parser.add_argument("--img-size", type=int, default=224, help="Square image input size.")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights for backbone models.",
    )
    parser.add_argument(
        "--no-brain-crop",
        action="store_true",
        help="Disable black-border brain cropping during preprocessing.",
    )
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=0,
        help="Number of initial epochs to freeze backbone weights.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing factor for CrossEntropyLoss (e.g. 0.1).",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for training and optional test-set evaluation."""
    from src.dataset import create_dataloaders, download_kaggle_dataset

    args = parse_args(argv)
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    if args.download_kaggle:
        data_dir = download_kaggle_dataset()

    loaders = create_dataloaders(
        data_dir=data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        val_size=args.val_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_brain_crop=not args.no_brain_crop,
    )

    class_names = loaders["class_names"]
    default_lrs = {
        "custom_cnn": 1e-3,
        "efficientnet_b0": 3e-4,
        "resnet50": 3e-4,
        "vit_b_16": 1e-4,
    }
    lr = args.lr if args.lr is not None else default_lrs.get(args.model, 3e-4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        args.model,
        num_classes=len(class_names),
        pretrained=not args.no_pretrained,
    )

    checkpoint_path = Path(args.output_dir) / f"{args.model}_best.pth"
    summary = fit_model(
        model,
        loaders["train"],
        loaders["val"],
        epochs=args.epochs,
        lr=lr,
        weight_decay=args.weight_decay,
        device=device,
        checkpoint_path=checkpoint_path,
        patience=args.patience,
        model_name=args.model,
        class_names=class_names,
        img_size=args.img_size,
        use_amp=not args.no_amp,
        log_dir=args.log_dir,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        label_smoothing=args.label_smoothing,
    )

    test_loader = loaders.get("test")
    if test_loader is not None:
        best_ckpt = _torch_load(checkpoint_path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_loss, test_acc = evaluate_epoch(
            model,
            test_loader,
            nn.CrossEntropyLoss(),
            device,
            use_amp=not args.no_amp,
        )
        summary["test_loss"] = float(test_loss)
        summary["test_acc"] = float(test_acc)
        print(f"Test evaluation | test_loss={test_loss:.4f} test_acc={test_acc:.4f}")
        if args.log_dir is not None:
            _write_history_logs(Path(args.log_dir), summary)

    return summary


if __name__ == "__main__":
    main()
