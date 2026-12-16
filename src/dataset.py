"""Dataset download, directory resolution, and PyTorch DataLoader builders."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from src.preprocessing import get_eval_transforms, get_train_transforms

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]

try:
    from sklearn.model_selection import train_test_split
except ImportError:  # pragma: no cover - exercised via fallback tests
    train_test_split = None  # type: ignore[assignment]

CLASS_NAMES: list[str] = ["glioma", "meningioma", "notumor", "pituitary"]

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)


def download_kaggle_dataset(
    dataset_slug: str = "masoudnickparvar/brain-tumor-mri-dataset",
) -> Path:
    """Download the Brain Tumor MRI dataset using ``kagglehub`` and return its path."""
    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "kagglehub is required to download the dataset. "
            "Install it via `pip install kagglehub`."
        ) from exc

    dataset_path = kagglehub.dataset_download(dataset_slug)
    return Path(dataset_path)


def _find_subdir_ci(parent: Path, target_name: str) -> Path | None:
    """Find an immediate subdirectory matching ``target_name`` (exact first, then CI)."""
    exact = parent / target_name
    if exact.is_dir():
        return exact

    target_lower = target_name.lower()
    for child in sorted(parent.iterdir(), key=lambda p: p.name.lower()):
        if child.is_dir() and child.name.lower() == target_lower:
            return child
    return None


def resolve_dataset_dirs(data_dir: str | Path) -> tuple[Path, Path | None]:
    """Locate ``Training`` (required) and ``Testing`` (optional) directories.

    Checks ``data_dir`` directly and one directory deeper to handle nested Kaggle
    archives. Raises ``FileNotFoundError`` if ``Training`` cannot be found.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset path is not a directory: {root}")

    candidates = [root] + sorted(
        (p for p in root.iterdir() if p.is_dir()),
        key=lambda p: p.name.lower(),
    )

    for candidate in candidates:
        train_dir = _find_subdir_ci(candidate, "Training")
        if train_dir is not None:
            test_dir = _find_subdir_ci(candidate, "Testing")
            return train_dir, test_dir

    raise FileNotFoundError(
        f"Could not locate a 'Training' directory inside '{root}' or one level deeper."
    )


class BrainTumorDataset(Dataset):  # type: ignore[valid-type,misc]
    """PyTorch Dataset loading Brain Tumor MRI images as RGB PIL Images."""

    def __init__(
        self,
        samples: Sequence[tuple[str | Path, int]],
        transform: Any = None,
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTorch is required to instantiate BrainTumorDataset. "
                "Install it via `pip install torch`."
            )
        self.samples: list[tuple[Path, int]] = [
            (Path(path), int(label)) for path, label in samples
        ]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image: Any = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def _collect_samples(
    split_dir: Path,
    class_to_idx: dict[str, int] | None = None,
) -> tuple[list[tuple[Path, int]], list[str], dict[str, int]]:
    """Scan ``split_dir/<class_name>/*`` and return sorted ``(path, idx)`` samples."""
    subdirs = {p.name: p for p in split_dir.iterdir() if p.is_dir()}
    if not subdirs:
        raise FileNotFoundError(f"No class subdirectories found in {split_dir}")

    if class_to_idx is None:
        ordered_names = [name for name in CLASS_NAMES if name in subdirs]
        extra_names = sorted(name for name in subdirs if name not in CLASS_NAMES)
        class_names = ordered_names + extra_names
        resolved_map = {name: idx for idx, name in enumerate(class_names)}
    else:
        resolved_map = dict(class_to_idx)
        class_names = sorted(resolved_map, key=lambda name: resolved_map[name])

    samples: list[tuple[Path, int]] = []
    for class_name in class_names:
        class_dir = subdirs.get(class_name)
        if class_dir is None:
            continue
        label = resolved_map[class_name]
        image_paths = sorted(
            (
                p
                for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda p: str(p),
        )
        for img_path in image_paths:
            samples.append((img_path, label))

    return samples, class_names, resolved_map


def _stratified_split_numpy_free(
    samples: Sequence[tuple[Path, int]],
    val_size: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Pure-Python deterministic stratified train/val split fallback."""
    by_label: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for item in samples:
        by_label[item[1]].append(item)

    rng = random.Random(seed)
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    for label in sorted(by_label):
        group = list(by_label[label])
        rng.shuffle(group)
        n_total = len(group)
        if n_total < 2:
            raise ValueError(
                f"Class index {label} has only {n_total} sample(s); "
                "at least 2 samples per class are required for a stratified split."
            )
        n_val = max(1, min(n_total - 1, round(n_total * val_size)))
        val_samples.extend(group[:n_val])
        train_samples.extend(group[n_val:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


def _stratified_split(
    samples: Sequence[tuple[Path, int]],
    val_size: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split samples into stratified train and validation lists."""
    if not (0.0 < val_size < 1.0):
        raise ValueError(f"val_size must be strictly between 0 and 1, got {val_size}")

    sample_list = list(samples)
    if train_test_split is not None:
        labels = [label for _, label in sample_list]
        train_list, val_list = train_test_split(
            sample_list,
            test_size=val_size,
            stratify=labels,
            random_state=seed,
        )
        return list(train_list), list(val_list)

    return _stratified_split_numpy_free(sample_list, val_size=val_size, seed=seed)


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    img_size: int = 224,
    val_size: float = 0.2,
    num_workers: int = 2,
    seed: int = 42,
    use_brain_crop: bool = True,
    pin_memory: bool | None = None,
) -> dict[str, Any]:
    """Build stratified train/val (and optional test) PyTorch DataLoaders."""
    if torch is None or DataLoader is None:
        raise ImportError(
            "PyTorch is required to create DataLoaders. "
            "Install it via `pip install torch torchvision`."
        )

    train_dir, test_dir = resolve_dataset_dirs(data_dir)
    all_train_samples, class_names, class_to_idx = _collect_samples(train_dir)
    if not all_train_samples:
        raise ValueError(f"No image files found under training directory: {train_dir}")

    train_samples, val_samples = _stratified_split(
        all_train_samples, val_size=val_size, seed=seed
    )

    train_transform = get_train_transforms(img_size=img_size, use_brain_crop=use_brain_crop)
    eval_transform = get_eval_transforms(img_size=img_size, use_brain_crop=use_brain_crop)

    train_dataset = BrainTumorDataset(train_samples, transform=train_transform)
    val_dataset = BrainTumorDataset(val_samples, transform=eval_transform)

    resolved_pin_memory = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=resolved_pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=resolved_pin_memory,
    )

    test_samples: list[tuple[Path, int]] = []
    test_loader: DataLoader | None = None
    if test_dir is not None:
        test_samples, _, _ = _collect_samples(test_dir, class_to_idx=class_to_idx)
        if test_samples:
            test_dataset = BrainTumorDataset(test_samples, transform=eval_transform)
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=resolved_pin_memory,
            )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "split_counts": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
    }
