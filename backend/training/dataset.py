"""Manifest-backed PyTorch dataset reusing ``preprocessing_service.py``.

Enforces a strict ``{"train", "val"}`` allowlist so the held-out ``test`` split
is never loaded or accessed by the training pipeline.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import (
    ALLOWED_TRAINING_SPLITS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PAD_COLOR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TrainingConfig,
)
from .utils import make_worker_init_fn

# Make ``app.services.preprocessing_service`` importable from either repo root or backend/.
_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.services.preprocessing_service import (  # noqa: E402
    decode_image_to_rgb,
    letterbox_resize,
    normalize_image,
)


@dataclass(frozen=True, slots=True)
class ManifestSample:
    """Single validated image sample loaded from the model-ready manifest."""

    image_path: Path
    relative_path: str
    label: str
    class_index: int
    split: str
    sha256: str


def load_class_to_index(audit_report_path: Path) -> dict[str, int]:
    """Load and validate the canonical ``class_to_index`` mapping from ``audit_report.json``."""
    if not audit_report_path.is_file():
        raise FileNotFoundError(f"Audit report not found: {audit_report_path}")

    data = json.loads(audit_report_path.read_text(encoding="utf-8"))
    mapping = data.get("class_to_index")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Missing or invalid 'class_to_index' in {audit_report_path}.")

    normalized: dict[str, int] = {}
    for label, idx in mapping.items():
        if not isinstance(label, str) or isinstance(idx, bool) or not isinstance(idx, int):
            raise ValueError(f"Invalid class_to_index entry: {label!r}: {idx!r}")
        normalized[label] = idx

    expected_indices = list(range(len(normalized)))
    if sorted(normalized.values()) != expected_indices:
        raise ValueError(
            f"class_to_index indices must be contiguous 0..{len(normalized) - 1}, "
            f"got {sorted(normalized.values())}."
        )
    return normalized


def _resolve_image_path(raw_path: str, repo_root: Path) -> Path:
    """Resolve a manifest POSIX path relative to ``repo_root`` (or keep absolute)."""
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (repo_root / candidate)


def load_manifest_samples(
    manifest_path: Path,
    split: str,
    class_to_index: dict[str, int],
    repo_root: Path,
    allowed_splits: frozenset[str] = ALLOWED_TRAINING_SPLITS,
) -> list[ManifestSample]:
    """Load samples for a single allowed split from the deduplicated CSV manifest.

    Raises:
        ValueError: If ``split`` is disallowed (e.g. ``"test"``), labels are unknown,
            or duplicate SHA-256 hashes appear within the split.
        FileNotFoundError: If ``manifest_path`` does not exist.
    """
    if split not in allowed_splits:
        raise ValueError(
            f"Split {split!r} is forbidden in the training pipeline. "
            f"Allowed splits: {sorted(allowed_splits)}."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")

    samples: list[ManifestSample] = []
    seen_hashes: set[str] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required_cols = {"image_path", "label", "split", "sha256"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Manifest {manifest_path} is missing required columns. "
                f"Expected {sorted(required_cols)}, found {reader.fieldnames}."
            )

        for row in reader:
            row_split = (row.get("split") or "").strip()
            if row_split != split:
                # Never access paths or data for other splits (including "test").
                continue

            raw_path = (row.get("image_path") or "").strip()
            label = (row.get("label") or "").strip()
            sha256 = (row.get("sha256") or "").strip()

            if label not in class_to_index:
                raise ValueError(f"Unknown label {label!r} in manifest row for {raw_path!r}.")
            if not sha256:
                raise ValueError(f"Missing sha256 hash in manifest row for {raw_path!r}.")
            if sha256 in seen_hashes:
                raise ValueError(
                    f"Duplicate SHA-256 {sha256} detected inside split {split!r}: {raw_path!r}."
                )
            seen_hashes.add(sha256)

            samples.append(
                ManifestSample(
                    image_path=_resolve_image_path(raw_path, repo_root),
                    relative_path=raw_path,
                    label=label,
                    class_index=class_to_index[label],
                    split=row_split,
                    sha256=sha256,
                )
            )

    if not samples:
        raise ValueError(f"No samples found for split {split!r} in {manifest_path}.")
    return samples


def verify_disjoint_splits(train_samples: Sequence[ManifestSample], val_samples: Sequence[ManifestSample]) -> None:
    """Assert that train and validation samples share zero SHA-256 hashes."""
    train_hashes = {s.sha256 for s in train_samples}
    val_hashes = {s.sha256 for s in val_samples}
    overlap = train_hashes & val_hashes
    if overlap:
        raise ValueError(f"Detected {len(overlap)} shared SHA-256 hashes between train and val splits.")


def count_samples_per_class(samples: Sequence[ManifestSample], num_classes: int) -> list[int]:
    """Return sample counts ordered by canonical class index ``0..num_classes-1``."""
    counts = [0] * num_classes
    for sample in samples:
        counts[sample.class_index] += 1
    return counts


def build_train_augmentation(config: TrainingConfig) -> transforms.Compose:
    """Build training-only augmentations producing a ``[0.0, 1.0]`` CHW tensor."""
    ops: list[object] = []
    if config.enable_augmentation:
        if config.random_horizontal_flip_p > 0:
            ops.append(transforms.RandomHorizontalFlip(p=config.random_horizontal_flip_p))
        if config.random_vertical_flip_p > 0:
            ops.append(transforms.RandomVerticalFlip(p=config.random_vertical_flip_p))
        if config.random_rotation_deg > 0:
            ops.append(
                transforms.RandomRotation(
                    degrees=config.random_rotation_deg,
                    fill=config.pad_color,
                )
            )
        if any(
            v > 0
            for v in (
                config.color_jitter_brightness,
                config.color_jitter_contrast,
                config.color_jitter_saturation,
                config.color_jitter_hue,
            )
        ):
            ops.append(
                transforms.ColorJitter(
                    brightness=config.color_jitter_brightness,
                    contrast=config.color_jitter_contrast,
                    saturation=config.color_jitter_saturation,
                    hue=config.color_jitter_hue,
                )
            )
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


class PlantVillageDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset wrapping manifest samples using ``preprocessing_service.py``.

    Both train and validation samples pass through the exact same
    ``decode_image_to_rgb`` + ``letterbox_resize`` geometry pipeline. Training
    samples optionally pass through PIL-based augmentations before conversion
    to ``[0, 1]`` tensors; validation samples reuse ``normalize_image`` directly.
    Both splits then receive ImageNet mean/std normalization.
    """

    def __init__(
        self,
        samples: Sequence[ManifestSample],
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        pad_color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        train_augmentation: transforms.Compose | None = None,
    ) -> None:
        if not samples:
            raise ValueError("samples must not be empty.")
        # Defense-in-depth: refuse to instantiate a training dataset containing test samples.
        forbidden = {s.split for s in samples if s.split not in ALLOWED_TRAINING_SPLITS}
        if forbidden:
            raise ValueError(
                f"PlantVillageDataset received forbidden split(s) {sorted(forbidden)}. "
                f"Allowed splits: {sorted(ALLOWED_TRAINING_SPLITS)}."
            )

        self.samples = list(samples)
        self.image_size = image_size
        self.pad_color = pad_color
        self.train_augmentation = train_augmentation
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        raw_bytes = sample.image_path.read_bytes()

        # Reuse existing preprocessing_service for EXIF-aware RGB decoding and letterbox resize.
        rgb_array = decode_image_to_rgb(raw_bytes, pad_color=self.pad_color)
        padded, _, _, _ = letterbox_resize(
            rgb_array,
            target_size=self.image_size,
            pad_color=self.pad_color,
        )

        if self.train_augmentation is not None:
            # Apply training-only augmentations on the letterboxed RGB image, then scale to [0, 1].
            tensor = self.train_augmentation(Image.fromarray(padded))
        else:
            # Validation path matches serving preprocessing byte-for-byte prior to ImageNet norm.
            normalized_hwc = normalize_image(padded)
            chw = np.ascontiguousarray(np.transpose(normalized_hwc, (2, 0, 1)))
            tensor = torch.from_numpy(chw)

        tensor = self.normalize(tensor)
        return tensor, sample.class_index


def create_dataloaders(
    config: TrainingConfig,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, dict[str, int], list[int]]:
    """Build train and validation DataLoaders strictly from the model-ready manifest.

    Returns:
        Tuple of ``(train_loader, val_loader, class_to_index, train_class_counts)``.
    """
    class_to_index = load_class_to_index(config.audit_report_path)
    if len(class_to_index) != config.num_classes:
        raise ValueError(
            f"Config num_classes ({config.num_classes}) does not match "
            f"audit_report class_to_index count ({len(class_to_index)})."
        )

    train_samples = load_manifest_samples(
        manifest_path=config.manifest_path,
        split="train",
        class_to_index=class_to_index,
        repo_root=config.repo_root,
    )
    val_samples = load_manifest_samples(
        manifest_path=config.manifest_path,
        split="val",
        class_to_index=class_to_index,
        repo_root=config.repo_root,
    )
    verify_disjoint_splits(train_samples, val_samples)

    train_counts = count_samples_per_class(train_samples, num_classes=config.num_classes)

    train_dataset = PlantVillageDataset(
        samples=train_samples,
        image_size=config.image_size,
        pad_color=config.pad_color,
        mean=config.mean,
        std=config.std,
        train_augmentation=build_train_augmentation(config),
    )
    val_dataset = PlantVillageDataset(
        samples=val_samples,
        image_size=config.image_size,
        pad_color=config.pad_color,
        mean=config.mean,
        std=config.std,
        train_augmentation=None,
    )

    pin_memory = bool(config.pin_memory and device.type == "cuda")
    persistent_workers = config.num_workers > 0
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    worker_init = make_worker_init_fn(config.seed) if config.num_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=False,
        generator=generator,
        worker_init_fn=worker_init,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=False,
        worker_init_fn=worker_init,
    )

    return train_loader, val_loader, class_to_index, train_counts
