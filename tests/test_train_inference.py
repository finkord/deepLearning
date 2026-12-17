"""Unit tests for src/train.py, src/inference.py, and notebooks/train_colab.ipynb."""

from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

REPO_ROOT = Path(__file__).resolve().parent.parent

if HAS_TORCH and HAS_NUMPY and HAS_PIL:
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, TensorDataset

    from src.inference import GradCAM, find_target_layer, load_checkpoint, predict_image
    from src.train import CustomCNN, EarlyStopping, build_model, fit_model


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY and HAS_PIL, "torch, numpy, and Pillow are required")
class TestTrainAndInference(unittest.TestCase):
    """Tests for model building, early stopping, training loop, checkpointing, and Grad-CAM."""

    CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

    def test_custom_cnn_forward_shape(self) -> None:
        model = CustomCNN(num_classes=4)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 4))

    @unittest.skipUnless(HAS_TORCHVISION, "torchvision is required for efficientnet_b0")
    def test_efficientnet_b0_forward_shape_no_download(self) -> None:
        model = build_model("efficientnet_b0", num_classes=4, pretrained=False)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 4))

    def test_early_stopping_min_and_max_modes(self) -> None:
        es_min = EarlyStopping(patience=2, min_delta=0.05, mode="min")
        self.assertTrue(es_min.step(1.0))
        self.assertFalse(es_min.should_stop)
        # Improvement smaller than min_delta does not reset patience
        self.assertFalse(es_min.step(0.97))
        self.assertFalse(es_min.should_stop)
        self.assertFalse(es_min.step(0.99))
        self.assertTrue(es_min.should_stop)

        es_max = EarlyStopping(patience=2, min_delta=0.01, mode="max")
        self.assertTrue(es_max.step(0.5))
        self.assertTrue(es_max.step(0.6))
        self.assertFalse(es_max.step(0.605))
        self.assertFalse(es_max.should_stop)
        self.assertFalse(es_max.step(0.55))
        self.assertTrue(es_max.should_stop)

    def test_fit_model_load_checkpoint_and_predict_with_gradcam(self) -> None:
        torch.manual_seed(0)
        x_train = torch.randn(8, 3, 64, 64)
        y_train = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
        x_val = torch.randn(4, 3, 64, 64)
        y_val = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=True)
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=4, shuffle=False)

        model = build_model("custom_cnn", num_classes=4, pretrained=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            ckpt_path = tmp_root / "nested" / "models" / "custom_cnn_best.pth"
            log_dir = tmp_root / "logs"

            summary = fit_model(
                model,
                train_loader,
                val_loader,
                epochs=2,
                lr=1e-3,
                weight_decay=1e-4,
                device="cpu",
                checkpoint_path=ckpt_path,
                patience=3,
                model_name="custom_cnn",
                class_names=self.CLASS_NAMES,
                img_size=64,
                use_amp=False,
                log_dir=log_dir,
                freeze_backbone_epochs=1,
                label_smoothing=0.1,
            )

            self.assertTrue(ckpt_path.is_file())
            self.assertEqual(summary["epochs_ran"], 2)
            self.assertAlmostEqual(summary["label_smoothing"], 0.1)
            self.assertGreaterEqual(summary["best_epoch"], 1)

            json_path = log_dir / "custom_cnn_history.json"
            csv_path = log_dir / "custom_cnn_history.csv"
            self.assertTrue(json_path.is_file())
            self.assertTrue(csv_path.is_file())

            with json_path.open("r", encoding="utf-8") as fh:
                logged = json.load(fh)
            self.assertEqual(len(logged["history"]["epoch"]), 2)

            with csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)

            reloaded_model, metadata = load_checkpoint(ckpt_path, device="cpu")
            self.assertFalse(reloaded_model.training)
            self.assertEqual(metadata["class_names"], self.CLASS_NAMES)
            self.assertEqual(metadata["img_size"], 64)
            self.assertAlmostEqual(metadata["label_smoothing"], 0.1)

            target_layer = find_target_layer(reloaded_model)
            self.assertIsInstance(target_layer, torch.nn.Conv2d)

            # Synthetic MRI-like RGB image (bright center on dark background)
            img_arr = np.zeros((80, 90, 3), dtype=np.uint8)
            img_arr[15:65, 20:70] = 180
            pil_img = Image.fromarray(img_arr, mode="RGB")

            # Must succeed even when caller enters a torch.no_grad() context
            with torch.no_grad():
                result = predict_image(
                    pil_img,
                    model=reloaded_model,
                    class_names=self.CLASS_NAMES,
                    img_size=64,
                    device="cpu",
                    use_brain_crop=True,
                    return_gradcam=True,
                )

            self.assertIn(result["predicted_class"], self.CLASS_NAMES)
            self.assertEqual(result["predicted_class"], self.CLASS_NAMES[result["predicted_idx"]])
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)

            heatmap = result["heatmap"]
            self.assertIsNotNone(heatmap)
            self.assertEqual(heatmap.ndim, 2)
            self.assertGreaterEqual(float(heatmap.min()), 0.0)
            self.assertLessEqual(float(heatmap.max()), 1.0)

            overlay = result["overlay_image"]
            self.assertIsNotNone(overlay)
            self.assertEqual(overlay.mode, "RGB")
            self.assertEqual(overlay.size, result["cropped_image"].size)

            # Verify direct GradCAM usage inside no_grad as well
            cam = GradCAM(reloaded_model)
            with torch.no_grad():
                direct_map = cam(torch.randn(1, 3, 64, 64))
            self.assertEqual(direct_map.shape, (64, 64))


class TestColabNotebook(unittest.TestCase):
    """Validate structure and required sections of notebooks/train_colab.ipynb."""

    def test_notebook_valid_json_and_cells(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "train_colab.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook at {nb_path}")

        with nb_path.open("r", encoding="utf-8") as fh:
            nb = json.load(fh)

        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 7)

        all_source = "\n".join(
            "".join(cell.get("source", [])) for cell in cells
        )
        expected_snippets = [
            "torch.cuda.is_available()",
            "nvidia-smi",
            "https://github.com/finkord/deepLearning.git",
            "requirements.txt",
            "google.colab",
            "kagglehub.dataset_download(\"masoudnickparvar/brain-tumor-mri-dataset\")",
            "--model custom_cnn",
            "--model efficientnet_b0",
            "--freeze-backbone-epochs 3",
            "predict_image",
        ]
        for snippet in expected_snippets:
            self.assertIn(snippet, all_source, f"Notebook missing expected snippet: {snippet}")


if __name__ == "__main__":
    unittest.main()
