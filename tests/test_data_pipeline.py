"""Unit tests for the Brain Tumor MRI preprocessing and dataset pipeline."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_PIL = importlib.util.find_spec("PIL") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
_HAS_DATA_DEPS = _HAS_NUMPY and _HAS_PIL
_HAS_TORCH_DEPS = _HAS_DATA_DEPS and _HAS_TORCH and _HAS_TORCHVISION

if _HAS_DATA_DEPS:
    import numpy as np
    from PIL import Image, ImageDraw

    from src.preprocessing import BrainCropTransform, IMAGENET_MEAN, IMAGENET_STD, crop_brain

if _HAS_TORCH_DEPS:
    import torch

    from src.dataset import CLASS_NAMES, create_dataloaders, resolve_dataset_dirs
    from src.preprocessing import get_eval_transforms, get_train_transforms


def _make_synthetic_mri(
    size: tuple[int, int] = (160, 160),
    bbox: tuple[int, int, int, int] = (40, 35, 120, 125),
    fill: tuple[int, int, int] = (200, 200, 200),
) -> "Image.Image":
    """Create a synthetic black-bordered MRI-like image with a bright ellipse."""
    img = Image.new("RGB", size, color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse(bbox, fill=fill)
    return img


@unittest.skipUnless(_HAS_DATA_DEPS, "Requires numpy and Pillow")
class TestPreprocessing(unittest.TestCase):
    """Tests for brain cropping and preprocessing utilities."""

    def test_crop_brain_removes_black_borders_pil(self) -> None:
        img = _make_synthetic_mri(size=(160, 160), bbox=(40, 35, 120, 125))
        cropped = crop_brain(img, threshold=45, margin=0)

        self.assertIsInstance(cropped, Image.Image)
        self.assertEqual(cropped.mode, "RGB")
        self.assertLess(cropped.width, img.width)
        self.assertLess(cropped.height, img.height)
        self.assertGreater(cropped.width, 40)
        self.assertGreater(cropped.height, 45)
        self.assertGreater(float(np.asarray(cropped).mean()), float(np.asarray(img).mean()))

    def test_crop_brain_numpy_fallback(self) -> None:
        img = _make_synthetic_mri(size=(160, 160), bbox=(40, 35, 120, 125))
        with mock.patch("src.preprocessing.cv2", None):
            cropped = crop_brain(np.asarray(img), threshold=45, margin=4)

        self.assertIsInstance(cropped, Image.Image)
        self.assertEqual(cropped.mode, "RGB")
        self.assertLess(cropped.width, img.width)
        self.assertLess(cropped.height, img.height)
        self.assertGreater(cropped.width, 40)
        self.assertGreater(cropped.height, 45)

    def test_crop_brain_all_black_safe_fallback(self) -> None:
        black_img = Image.new("RGB", (128, 96), color=(0, 0, 0))
        cropped = crop_brain(black_img, threshold=45, margin=0)
        self.assertEqual(cropped.mode, "RGB")
        self.assertEqual(cropped.size, black_img.size)

        with mock.patch("src.preprocessing.cv2", None):
            cropped_np = crop_brain(black_img, threshold=45, margin=0)
        self.assertEqual(cropped_np.mode, "RGB")
        self.assertEqual(cropped_np.size, black_img.size)

    def test_brain_crop_transform_callable(self) -> None:
        img = _make_synthetic_mri(size=(140, 140), bbox=(35, 35, 105, 105))
        transform = BrainCropTransform(threshold=45, margin=2)
        out = transform(img)
        self.assertIsInstance(out, Image.Image)
        self.assertLess(out.width, img.width)
        self.assertLess(out.height, img.height)
        self.assertIn("BrainCropTransform", repr(transform))


@unittest.skipUnless(_HAS_TORCH_DEPS, "Requires torch, torchvision, numpy, and Pillow")
class TestTransformsAndDataLoaders(unittest.TestCase):
    """Tests for transform pipelines, directory resolution, and DataLoaders."""

    def test_constants(self) -> None:
        self.assertEqual(IMAGENET_MEAN, (0.485, 0.456, 0.406))
        self.assertEqual(IMAGENET_STD, (0.229, 0.224, 0.225))
        self.assertEqual(CLASS_NAMES, ["glioma", "meningioma", "notumor", "pituitary"])

    def test_train_and_eval_transform_shapes(self) -> None:
        img = _make_synthetic_mri()
        for use_crop in (True, False):
            train_tf = get_train_transforms(img_size=224, use_brain_crop=use_crop)
            eval_tf = get_eval_transforms(img_size=224, use_brain_crop=use_crop)

            train_tensor = train_tf(img)
            eval_tensor_a = eval_tf(img)
            eval_tensor_b = eval_tf(img)

            self.assertIsInstance(train_tensor, torch.Tensor)
            self.assertEqual(tuple(train_tensor.shape), (3, 224, 224))
            self.assertEqual(tuple(eval_tensor_a.shape), (3, 224, 224))
            self.assertTrue(torch.allclose(eval_tensor_a, eval_tensor_b))

    def test_resolve_dataset_dirs_direct_and_nested(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                resolve_dataset_dirs(root)

            nested = root / "archive"
            (nested / "Training").mkdir(parents=True)
            train_dir, test_dir = resolve_dataset_dirs(root)
            self.assertEqual(train_dir, nested / "Training")
            self.assertIsNone(test_dir)

            (nested / "Testing").mkdir()
            train_dir, test_dir = resolve_dataset_dirs(root)
            self.assertEqual(train_dir, nested / "Training")
            self.assertEqual(test_dir, nested / "Testing")

    def _populate_synthetic_dataset(
        self,
        root: Path,
        train_per_class: int = 10,
        test_per_class: int = 3,
    ) -> None:
        for idx, cls_name in enumerate(CLASS_NAMES):
            train_cls_dir = root / "Training" / cls_name
            train_cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(train_per_class):
                img = _make_synthetic_mri(fill=(140 + idx * 20, 160, 180))
                img.save(train_cls_dir / f"{cls_name}_train_{i}.png")

            if test_per_class > 0:
                test_cls_dir = root / "Testing" / cls_name
                test_cls_dir.mkdir(parents=True, exist_ok=True)
                for i in range(test_per_class):
                    img = _make_synthetic_mri(fill=(140 + idx * 20, 160, 180))
                    img.save(test_cls_dir / f"{cls_name}_test_{i}.png")

    def test_create_dataloaders_stratified_and_no_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._populate_synthetic_dataset(root, train_per_class=10, test_per_class=3)

            result = create_dataloaders(
                data_dir=root,
                batch_size=4,
                img_size=224,
                val_size=0.2,
                num_workers=0,
                seed=42,
                use_brain_crop=True,
                pin_memory=False,
            )

            self.assertEqual(result["class_names"], CLASS_NAMES)
            self.assertEqual(
                result["class_to_idx"],
                {name: idx for idx, name in enumerate(CLASS_NAMES)},
            )
            self.assertEqual(
                result["split_counts"],
                {"train": 32, "val": 8, "test": 12},
            )
            self.assertIsNotNone(result["test"])

            train_samples = result["train"].dataset.samples
            val_samples = result["val"].dataset.samples
            train_paths = {p for p, _ in train_samples}
            val_paths = {p for p, _ in val_samples}
            self.assertTrue(train_paths.isdisjoint(val_paths))

            for label in range(len(CLASS_NAMES)):
                self.assertEqual(sum(1 for _, y in train_samples if y == label), 8)
                self.assertEqual(sum(1 for _, y in val_samples if y == label), 2)

            train_images, train_labels = next(iter(result["train"]))
            val_images, val_labels = next(iter(result["val"]))
            test_images, test_labels = next(iter(result["test"]))

            self.assertEqual(tuple(train_images.shape), (4, 3, 224, 224))
            self.assertEqual(tuple(train_labels.shape), (4,))
            self.assertEqual(tuple(val_images.shape), (4, 3, 224, 224))
            self.assertEqual(tuple(val_labels.shape), (4,))
            self.assertEqual(tuple(test_images.shape), (4, 3, 224, 224))
            self.assertEqual(tuple(test_labels.shape), (4,))

    def test_create_dataloaders_pure_python_stratified_fallback_no_testing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._populate_synthetic_dataset(root, train_per_class=5, test_per_class=0)

            with mock.patch("src.dataset.train_test_split", None):
                result = create_dataloaders(
                    data_dir=root,
                    batch_size=4,
                    img_size=224,
                    val_size=0.2,
                    num_workers=0,
                    seed=123,
                    use_brain_crop=False,
                    pin_memory=False,
                )

            self.assertIsNone(result["test"])
            self.assertEqual(result["split_counts"], {"train": 16, "val": 4, "test": 0})
            val_samples = result["val"].dataset.samples
            for label in range(len(CLASS_NAMES)):
                self.assertEqual(sum(1 for _, y in val_samples if y == label), 1)


if __name__ == "__main__":
    unittest.main()
