"""Unit tests for src/evaluate.py, src/compare_models.py, notebooks, and Streamlit app."""

from __future__ import annotations

import importlib.util
import json
import py_compile
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HAS_SEABORN = importlib.util.find_spec("seaborn") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None

REPO_ROOT = Path(__file__).resolve().parent.parent


def _create_synthetic_dataset(root: Path, class_names: list[str], n_per_class: int = 4) -> None:
    """Create a synthetic Training/ and Testing/ 4-class image folder."""
    from PIL import Image
    import numpy as np

    rng = np.random.default_rng(42)
    for split in ("Training", "Testing"):
        for idx, cls in enumerate(class_names):
            cls_dir = root / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for sample_i in range(n_per_class):
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                arr[16:48, 16:48, idx % 3] = 220
                Image.fromarray(arr, mode="RGB").save(cls_dir / f"{cls}_{sample_i}.png")


class TestNotebooksAndApp(unittest.TestCase):
    """Validate notebook JSON structure and Streamlit app syntax/helpers."""

    def test_eda_notebook_valid_json(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "01_eda.ipynb"
        self.assertTrue(nb_path.is_file())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("nbformat"), 4)
        self.assertGreaterEqual(len(data.get("cells", [])), 8)

    def test_resnet50_notebook_valid_json(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "train_resnet50_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("nbformat"), 4)
        self.assertGreaterEqual(len(data.get("cells", [])), 8)

    def test_vit_notebook_valid_json(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "train_vit_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("nbformat"), 4)
        self.assertGreaterEqual(len(data.get("cells", [])), 8)

    def test_streamlit_app_compiles_and_helpers(self) -> None:
        app_path = REPO_ROOT / "app" / "streamlit_app.py"
        self.assertTrue(app_path.is_file())
        py_compile.compile(str(app_path), doraise=True)

        if HAS_STREAMLIT and HAS_TORCH and HAS_PIL:
            import io
            import zipfile
            from app.streamlit_app import (
                discover_checkpoints,
                discover_sample_images,
                extract_images_from_zip,
                format_class_metadata,
                load_images_from_directory,
            )

            info = format_class_metadata("glioma")
            self.assertEqual(info["label"], "Glioma Tumor")
            self.assertIn("High Priority", info["priority"])

            notumor_info = format_class_metadata("notumor")
            self.assertEqual(notumor_info["label"], "No Tumor")

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                self.assertEqual(discover_checkpoints(tmp_path / "missing"), [])
                self.assertEqual(discover_sample_images(tmp_path / "missing"), [])

                # Verify folder and ZIP batch helpers
                sub = tmp_path / "batch" / "nested"
                sub.mkdir(parents=True, exist_ok=True)
                (sub / "scan1.png").write_bytes(b"fake-png-1")
                (sub / "notes.txt").write_text("ignore me", encoding="utf-8")
                dir_entries, dir_warnings = load_images_from_directory(tmp_path / "batch")
                self.assertEqual(len(dir_entries), 1)
                self.assertEqual(dir_entries[0][0], "nested/scan1.png")
                self.assertEqual(dir_warnings, [])

                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as zf:
                    zf.writestr("folder/a.jpg", b"fake-jpg")
                    zf.writestr("__MACOSX/._a.jpg", b"junk")
                    zf.writestr("folder/readme.txt", b"ignore")
                zip_entries, zip_warnings = extract_images_from_zip(buf.getvalue())
                self.assertEqual(len(zip_entries), 1)
                self.assertEqual(zip_entries[0][0], "folder/a.jpg")
                self.assertEqual(zip_warnings, [])


@unittest.skipUnless(
    HAS_TORCH and HAS_PIL and HAS_SKLEARN and HAS_MATPLOTLIB and HAS_SEABORN,
    "torch, Pillow, scikit-learn, matplotlib, and seaborn are required",
)
class TestEvaluateAndCompare(unittest.TestCase):
    """End-to-end tests for src/evaluate.py, src/compare_models.py, and ResNet50/ViT builders."""

    CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

    @unittest.skipUnless(HAS_TORCHVISION, "torchvision is required for resnet50 and vit_b_16")
    def test_resnet50_and_vit_forward_shapes_no_download(self) -> None:
        import torch
        from src.train import build_model

        x = torch.randn(2, 3, 224, 224)
        resnet = build_model("resnet50", num_classes=4, pretrained=False)
        self.assertEqual(tuple(resnet(x).shape), (2, 4))

        vit = build_model("vit_b_16", num_classes=4, pretrained=False)
        self.assertEqual(tuple(vit(x).shape), (2, 4))

    def test_evaluate_metrics_and_plots_without_torchvision(self) -> None:
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from src.evaluate import (
            benchmark_inference_time,
            collect_predictions,
            compute_classification_metrics,
            plot_confusion_matrix,
            plot_roc_curves,
        )
        from src.train import CustomCNN

        model = CustomCNN(num_classes=4)
        inputs = torch.randn(16, 3, 64, 64)
        targets = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)

        y_true, y_pred, y_prob = collect_predictions(model, loader, device="cpu", use_amp=False)
        self.assertEqual(y_true.shape, (16,))
        self.assertEqual(y_pred.shape, (16,))
        self.assertEqual(y_prob.shape, (16, 4))

        metrics = compute_classification_metrics(y_true, y_pred, y_prob, self.CLASS_NAMES)
        self.assertIn("accuracy", metrics)
        self.assertIn("macro_recall", metrics)
        self.assertIn("roc_auc_macro", metrics)
        self.assertIsNotNone(metrics["roc_auc_macro"])

        timing = benchmark_inference_time(model, img_size=64, device="cpu", warmup_runs=1, timed_runs=3)
        self.assertGreater(timing["mean_ms"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cm_path = plot_confusion_matrix(
                np.asarray(metrics["confusion_matrix"]),
                self.CLASS_NAMES,
                tmp_path / "cm.png",
            )
            roc_path = plot_roc_curves(y_true, y_prob, self.CLASS_NAMES, tmp_path / "roc.png")
            self.assertTrue(cm_path.is_file())
            self.assertTrue(roc_path.is_file())

    @unittest.skipUnless(HAS_TORCHVISION, "torchvision is required for create_dataloaders")
    def test_evaluate_checkpoint_end_to_end(self) -> None:
        import torch
        from src.evaluate import evaluate_checkpoint
        from src.train import CustomCNN

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            eval_dir = tmp_path / "eval"
            ckpt_path = tmp_path / "custom_cnn_best.pth"

            _create_synthetic_dataset(data_dir, self.CLASS_NAMES, n_per_class=6)

            model = CustomCNN(num_classes=4)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": "custom_cnn",
                    "num_classes": 4,
                    "class_names": self.CLASS_NAMES,
                    "img_size": 64,
                },
                ckpt_path,
            )

            report = evaluate_checkpoint(
                checkpoint_path=ckpt_path,
                data_dir=data_dir,
                split="test",
                output_dir=eval_dir,
                batch_size=4,
                num_workers=0,
                use_brain_crop=False,
                device="cpu",
                benchmark_runs=3,
                use_amp=False,
            )

            self.assertEqual(report["model_name"], "custom_cnn")
            self.assertEqual(report["num_samples"], 24)
            self.assertIn("accuracy", report)
            self.assertIn("macro_recall", report)
            self.assertIn("macro_f1", report)
            self.assertIn("roc_auc_macro", report)
            self.assertIn("mean_ms", report["inference_time"])
            self.assertTrue(Path(report["artifacts"]["metrics_json"]).is_file())
            self.assertTrue(Path(report["artifacts"]["confusion_matrix_png"]).is_file())
            self.assertTrue(Path(report["artifacts"]["roc_curves_png"]).is_file())

    @unittest.skipUnless(HAS_PANDAS, "pandas is required for compare_models")
    def test_compare_models_end_to_end(self) -> None:
        from src.compare_models import generate_comparison_artifacts

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_dir = tmp_path / "eval"
            log_dir = tmp_path / "logs"
            out_dir = tmp_path / "reports"
            eval_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)

            for name, acc, f1, ms in [
                ("custom_cnn", 0.78, 0.77, 12.5),
                ("resnet50", 0.94, 0.93, 28.0),
            ]:
                metrics_payload = {
                    "model_name": name,
                    "accuracy": acc,
                    "macro_precision": f1,
                    "macro_recall": f1,
                    "macro_f1": f1,
                    "roc_auc_macro": acc + 0.03,
                    "total_params": 1_500_000 if name == "custom_cnn" else 23_500_000,
                    "checkpoint_size_mb": 6.0 if name == "custom_cnn" else 90.0,
                    "inference_time": {"mean_ms": ms, "throughput_img_per_sec": 1000.0 / ms},
                    "per_class": {
                        cls: {"recall": f1, "precision": f1, "f1": f1}
                        for cls in self.CLASS_NAMES
                    },
                }
                (eval_dir / f"{name}_metrics.json").write_text(
                    json.dumps(metrics_payload), encoding="utf-8"
                )

                history_payload = {
                    "model_name": name,
                    "history": {
                        "epoch": [1, 2, 3],
                        "val_loss": [0.9, 0.6, 0.4],
                        "val_acc": [0.6, 0.75, acc],
                    },
                }
                (log_dir / f"{name}_history.json").write_text(
                    json.dumps(history_payload), encoding="utf-8"
                )

            artifacts = generate_comparison_artifacts(
                eval_dir=eval_dir,
                log_dir=log_dir,
                output_dir=out_dir,
            )

            self.assertTrue(Path(artifacts["csv_path"]).is_file())
            self.assertTrue(Path(artifacts["md_path"]).is_file())
            self.assertTrue(Path(artifacts["metrics_png"]).is_file())
            self.assertTrue(Path(artifacts["recall_png"]).is_file())
            self.assertTrue(Path(artifacts["tradeoff_png"]).is_file())
            self.assertTrue(Path(artifacts["curves_png"]).is_file())
            self.assertEqual(artifacts["dataframe"].iloc[0]["Model"], "resnet50")
