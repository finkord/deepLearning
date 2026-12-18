"""Model comparison script: aggregates evaluation JSONs and training logs into tables and charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_evaluation_reports(eval_dir: str | Path) -> list[dict[str, Any]]:
    """Load all ``*_metrics.json`` evaluation reports from ``eval_dir``."""
    directory = Path(eval_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Evaluation directory does not exist: {directory}")

    reports: list[dict[str, Any]] = []
    for json_path in sorted(directory.glob("*_metrics.json")):
        with json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        reports.append(data)

    if not reports:
        raise FileNotFoundError(f"No '*_metrics.json' files found in {directory}")
    return reports


def build_comparison_dataframe(reports: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a summary comparison DataFrame sorted by Macro F1 descending."""
    rows: list[dict[str, Any]] = []
    for report in reports:
        timing = report.get("inference_time", {})
        total_params = report.get("total_params")
        params_m = float(total_params) / 1e6 if total_params is not None else np.nan
        roc_auc = report.get("roc_auc_macro")

        rows.append(
            {
                "Model": str(report.get("model_name", "unknown")),
                "Accuracy": float(report.get("accuracy", 0.0)),
                "Macro Precision": float(report.get("macro_precision", 0.0)),
                "Macro Recall": float(report.get("macro_recall", 0.0)),
                "Macro F1": float(report.get("macro_f1", 0.0)),
                "ROC-AUC (Macro)": float(roc_auc) if roc_auc is not None else np.nan,
                "Inference Time (ms)": float(timing.get("mean_ms", np.nan)),
                "Throughput (img/s)": float(timing.get("throughput_img_per_sec", np.nan)),
                "Parameters (M)": params_m,
                "Checkpoint Size (MB)": float(report.get("checkpoint_size_mb", np.nan)),
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values(by="Macro F1", ascending=False, kind="mergesort").reset_index(drop=True)


def _format_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without extra dependencies."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in headers:
            val = row[col]
            if isinstance(val, str):
                cells.append(val)
            elif pd.isna(val):
                cells.append("N/A")
            elif col in ("Parameters (M)", "Checkpoint Size (MB)", "Inference Time (ms)"):
                cells.append(f"{float(val):.2f}")
            elif col == "Throughput (img/s)":
                cells.append(f"{float(val):.1f}")
            else:
                cells.append(f"{float(val):.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save_comparison_tables(df: pd.DataFrame, output_dir: str | Path) -> tuple[Path, Path]:
    """Save the comparison table as both CSV and Markdown files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "model_comparison.csv"
    df.to_csv(csv_path, index=False)

    md_path = out / "model_comparison.md"
    md_content = "# Model Comparison Summary\n\n" + _format_markdown_table(df)
    md_path.write_text(md_content, encoding="utf-8")
    return csv_path, md_path


def plot_metric_comparison(df: pd.DataFrame, output_dir: str | Path) -> Path:
    """Plot a grouped bar chart of Accuracy, Macro Recall, Macro F1, and ROC-AUC."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "model_comparison_metrics.png"

    metrics = ["Accuracy", "Macro Recall", "Macro F1", "ROC-AUC (Macro)"]
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.19

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 2.4), 5.5))
    for idx, metric in enumerate(metrics):
        vals = df[metric].fillna(0.0).to_numpy(dtype=np.float64)
        offset = (idx - (len(metrics) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=metric)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend(loc="lower right", ncol=2, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_class_recall(reports: list[dict[str, Any]], output_dir: str | Path) -> Path:
    """Plot a grouped bar chart of per-class Recall across all evaluated models."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "model_comparison_recall.png"

    first_classes = list(reports[0].get("per_class", {}).keys())
    if not first_classes:
        first_classes = list(reports[0].get("class_names", []))

    x = np.arange(len(first_classes))
    width = min(0.24, 0.8 / max(1, len(reports)))

    fig, ax = plt.subplots(figsize=(max(8, len(first_classes) * 2.0), 5.2))
    for idx, report in enumerate(reports):
        model_name = str(report.get("model_name", f"model_{idx}"))
        per_class = report.get("per_class", {})
        recalls = [float(per_class.get(cls, {}).get("recall", 0.0)) for cls in first_classes]
        offset = (idx - (len(reports) - 1) / 2.0) * width
        bars = ax.bar(x + offset, recalls, width, label=model_name)
        for bar, val in zip(bars, recalls):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(first_classes, fontsize=10)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Recall (Sensitivity)")
    ax.set_title("Per-Class Recall Comparison Across Models")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_speed_accuracy_tradeoff(df: pd.DataFrame, output_dir: str | Path) -> Path:
    """Plot a scatter chart of single-image Inference Time (ms) vs Macro F1."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "model_comparison_tradeoff.png"

    fig, ax = plt.subplots(figsize=(8, 5.5))
    valid = df.dropna(subset=["Inference Time (ms)", "Macro F1"])
    sizes = np.clip(valid["Parameters (M)"].fillna(5.0).to_numpy() * 25.0, 80.0, 600.0)

    ax.scatter(
        valid["Inference Time (ms)"],
        valid["Macro F1"],
        s=sizes,
        alpha=0.8,
        edgecolors="black",
        linewidth=1.0,
    )

    for _, row in valid.iterrows():
        ax.annotate(
            str(row["Model"]),
            (float(row["Inference Time (ms)"]), float(row["Macro F1"])),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
        )

    ax.set_xlabel("Mean Single-Image Inference Time (ms)")
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("Speed vs. Macro F1 Trade-off (bubble size ~ parameter count)")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_curves(log_dir: str | Path, output_dir: str | Path) -> Path | None:
    """Plot combined validation loss and accuracy curves from ``*_history.json`` logs."""
    logs_path = Path(log_dir)
    if not logs_path.is_dir():
        return None

    history_files = sorted(logs_path.glob("*_history.json"))
    if not history_files:
        return None

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "model_comparison_curves.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plotted = 0
    for json_path in history_files:
        with json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        history = data.get("history", {})
        epochs = history.get("epoch", [])
        val_loss = history.get("val_loss", [])
        val_acc = history.get("val_acc", [])
        if not epochs or not val_loss or not val_acc:
            continue

        label = str(data.get("model_name", json_path.stem.replace("_history", "")))
        axes[0].plot(epochs, val_loss, marker="o", markersize=3, lw=2, label=label)
        axes[1].plot(epochs, val_acc, marker="o", markersize=3, lw=2, label=label)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    axes[0].set_title("Validation Loss Across Models")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Accuracy Across Models")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_comparison_artifacts(
    eval_dir: str | Path = "reports/eval",
    log_dir: str | Path = "logs",
    output_dir: str | Path = "reports",
) -> dict[str, Any]:
    """Generate comparison tables (CSV, Markdown) and charts from evaluation reports."""
    reports = load_evaluation_reports(eval_dir)
    df = build_comparison_dataframe(reports)
    csv_path, md_path = save_comparison_tables(df, output_dir)
    metrics_png = plot_metric_comparison(df, output_dir)
    recall_png = plot_per_class_recall(reports, output_dir)
    tradeoff_png = plot_speed_accuracy_tradeoff(df, output_dir)
    curves_png = plot_training_curves(log_dir, output_dir)

    return {
        "dataframe": df,
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "metrics_png": str(metrics_png),
        "recall_png": str(recall_png),
        "tradeoff_png": str(tradeoff_png),
        "curves_png": str(curves_png) if curves_png is not None else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for generating model comparison artifacts."""
    parser = argparse.ArgumentParser(
        description="Aggregate evaluation JSONs and generate model comparison tables and charts."
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default="reports/eval",
        help="Directory containing *_metrics.json evaluation reports.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory containing *_history.json training logs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports",
        help="Directory to save comparison CSV, Markdown, and PNG charts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for generating model comparison artifacts."""
    args = parse_args(argv)
    result = generate_comparison_artifacts(
        eval_dir=args.eval_dir,
        log_dir=args.log_dir,
        output_dir=args.output_dir,
    )
    print(f"Saved comparison CSV: {result['csv_path']}")
    print(f"Saved comparison Markdown: {result['md_path']}")
    return result


if __name__ == "__main__":
    main()
