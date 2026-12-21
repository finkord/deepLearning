"""Model evaluation script: classification metrics, ROC-AUC, confusion matrix, and inference timing."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src.dataset import create_dataloaders, download_kaggle_dataset
from src.inference import load_checkpoint


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred, y_prob)."""
    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    model.eval()

    amp_enabled = bool(use_amp and resolved_device.type == "cuda")
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for inputs, targets in loader:
        inputs = inputs.to(resolved_device, non_blocking=True)
        autocast_ctx = torch.amp.autocast("cuda") if amp_enabled else nullcontext()
        with autocast_ctx:
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)

        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())

    if not all_targets:
        raise ValueError("Evaluation DataLoader yielded 0 samples.")

    y_true = np.concatenate(all_targets, axis=0).astype(np.int64)
    y_prob = np.concatenate(all_probs, axis=0).astype(np.float64)
    y_pred = np.argmax(y_prob, axis=1).astype(np.int64)
    return y_true, y_pred, y_prob


@torch.no_grad()
def benchmark_inference_time(
    model: nn.Module,
    img_size: int = 224,
    device: str | torch.device = "cpu",
    warmup_runs: int = 5,
    timed_runs: int = 30,
) -> dict[str, float]:
    """Measure single-image inference latency (ms) and throughput (img/s)."""
    if timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs}.")

    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    model.eval()

    dummy_input = torch.randn(1, 3, img_size, img_size, device=resolved_device)

    for _ in range(max(0, warmup_runs)):
        _ = model(dummy_input)
        if resolved_device.type == "cuda":
            torch.cuda.synchronize(resolved_device)

    latencies_ms: list[float] = []
    for _ in range(timed_runs):
        if resolved_device.type == "cuda":
            torch.cuda.synchronize(resolved_device)
        start = time.perf_counter()
        _ = model(dummy_input)
        if resolved_device.type == "cuda":
            torch.cuda.synchronize(resolved_device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput_img_per_sec": float(1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics including ROC-AUC."""
    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total_samples = int(cm.sum())

    roc_auc_macro: float | None = None
    roc_auc_weighted: float | None = None
    present_classes = set(np.unique(y_true).tolist())
    if len(present_classes) == num_classes and num_classes >= 2:
        try:
            roc_auc_macro = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels)
            )
            roc_auc_weighted = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted", labels=labels)
            )
        except ValueError:
            roc_auc_macro = None
            roc_auc_weighted = None

    per_class: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total_samples - tp - fp - fn)
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        y_bin = (y_true == idx).astype(np.int64)
        class_auc: float | None = None
        if len(np.unique(y_bin)) == 2:
            try:
                class_auc = float(roc_auc_score(y_bin, y_prob[:, idx]))
            except ValueError:
                class_auc = None

        per_class[name] = {
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "specificity": specificity,
            "f1": float(per_f1[idx]),
            "roc_auc": class_auc,
            "support": int(per_support[idx]),
        }

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_weighted": roc_auc_weighted,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save side-by-side raw and normalized confusion matrices as a PNG."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_arr.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_arr, dtype=np.float64),
        where=row_sums > 0,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} (Counts)")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} (Row-Normalized)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str = "Multi-Class ROC Curves",
) -> Path:
    """Save One-vs-Rest ROC curves per class and macro-average curve as a PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    if y_bin.ndim == 1:
        y_bin = np.column_stack([1 - y_bin, y_bin])

    fig, ax = plt.subplots(figsize=(8, 6))
    fpr_dict: dict[int, np.ndarray] = {}
    tpr_dict: dict[int, np.ndarray] = {}

    for idx, name in enumerate(class_names):
        if len(np.unique(y_bin[:, idx])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
        auc_val = roc_auc_score(y_bin[:, idx], y_prob[:, idx])
        fpr_dict[idx] = fpr
        tpr_dict[idx] = tpr
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")

    if fpr_dict:
        all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in fpr_dict]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in fpr_dict:
            mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
        mean_tpr /= len(fpr_dict)
        macro_auc = float(np.trapezoid(mean_tpr, all_fpr)) if hasattr(np, "trapezoid") else float(np.trapz(mean_tpr, all_fpr))
        ax.plot(
            all_fpr,
            mean_tpr,
            color="black",
            linestyle="--",
            lw=2.2,
            label=f"Macro-Average (AUC = {macro_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1.2, label="Random Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    *,
    split: str = "test",
    output_dir: str | Path = "reports/eval",
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    val_size: float = 0.2,
    use_brain_crop: bool = True,
    device: str | torch.device | None = None,
    benchmark_runs: int = 30,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint on test/val split and export JSON + plots."""
    if split not in ("test", "val"):
        raise ValueError(f"split must be 'test' or 'val', got {split!r}.")

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, metadata = load_checkpoint(ckpt_path, device=resolved_device)
    model_name = str(metadata.get("model_name", ckpt_path.stem))
    img_size = int(metadata.get("img_size", 224))
    ckpt_class_names = list(metadata.get("class_names", []))

    loaders = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        img_size=img_size,
        val_size=val_size,
        num_workers=num_workers,
        seed=seed,
        use_brain_crop=use_brain_crop,
    )

    target_loader = loaders.get(split)
    if target_loader is None:
        raise ValueError(
            f"Requested split='{split}' is not available in dataset directory '{data_dir}'."
        )

    class_names = ckpt_class_names or list(loaders["class_names"])
    y_true, y_pred, y_prob = collect_predictions(
        model, target_loader, device=resolved_device, use_amp=use_amp
    )
    metrics = compute_classification_metrics(y_true, y_pred, y_prob, class_names=class_names)
    timing = benchmark_inference_time(
        model, img_size=img_size, device=resolved_device, warmup_runs=5, timed_runs=benchmark_runs
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    checkpoint_size_mb = float(ckpt_path.stat().st_size / (1024 * 1024))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        out_dir / f"{model_name}_confusion_matrix.png",
        title=f"{model_name} ({split})",
    )
    roc_path = plot_roc_curves(
        y_true,
        y_prob,
        class_names,
        out_dir / f"{model_name}_roc_curves.png",
        title=f"{model_name} ROC Curves ({split})",
    )

    report: dict[str, Any] = {
        "model_name": model_name,
        "checkpoint_path": str(ckpt_path),
        "split": split,
        "num_samples": int(len(y_true)),
        "img_size": img_size,
        "device": str(resolved_device),
        "class_names": class_names,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "checkpoint_size_mb": checkpoint_size_mb,
        "inference_time": timing,
        "artifacts": {
            "confusion_matrix_png": str(cm_path),
            "roc_curves_png": str(roc_path),
        },
        **metrics,
    }

    json_path = out_dir / f"{model_name}_metrics.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    report["artifacts"]["metrics_json"] = str(json_path)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Brain Tumor MRI checkpoint on test or val data."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Root directory containing Training/ and Testing/ folders.",
    )
    parser.add_argument(
        "--download-kaggle",
        action="store_true",
        help="Download the Kaggle dataset via kagglehub before evaluating.",
    )
    parser.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/eval",
        help="Directory to store JSON metrics and PNG charts.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for val split.")
    parser.add_argument(
        "--no-brain-crop",
        action="store_true",
        help="Disable black-border brain cropping during preprocessing.",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=30,
        help="Number of timed single-image forward passes for latency benchmarking.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g., 'cuda' or 'cpu').",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision during evaluation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for model evaluation."""
    args = parse_args(argv)
    data_dir = download_kaggle_dataset() if args.download_kaggle else Path(args.data_dir)
    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_dir=data_dir,
        split=args.split,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_brain_crop=not args.no_brain_crop,
        device=args.device,
        benchmark_runs=args.benchmark_runs,
        use_amp=not args.no_amp,
    )
    print(
        f"[{report['model_name']}] split={report['split']} | "
        f"acc={report['accuracy']:.4f} | macro_recall={report['macro_recall']:.4f} | "
        f"macro_f1={report['macro_f1']:.4f} | roc_auc={report['roc_auc_macro']} | "
        f"latency={report['inference_time']['mean_ms']:.2f} ms"
    )
    return report


if __name__ == "__main__":
    main()
