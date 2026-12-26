"""Configuration dataclass and defaults for EfficientNet-B0 training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
BACKEND_DIR: Final[Path] = REPO_ROOT / "backend"

DEFAULT_MANIFEST_PATH: Final[Path] = BACKEND_DIR / "data" / "processed" / "mvp_15_model_ready_manifest.csv"
DEFAULT_AUDIT_REPORT_PATH: Final[Path] = BACKEND_DIR / "data" / "processed" / "audit_report.json"
DEFAULT_OUTPUT_DIR: Final[Path] = BACKEND_DIR / "artifacts" / "efficientnet_b0_mvp15"

DEFAULT_IMAGE_SIZE: Final[tuple[int, int]] = (224, 224)  # (height, width)
DEFAULT_PAD_COLOR: Final[tuple[int, int, int]] = (0, 0, 0)  # RGB black

IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)

# Strict allowlist: training and model selection must NEVER access the test split.
ALLOWED_TRAINING_SPLITS: Final[frozenset[str]] = frozenset({"train", "val"})

VALID_CLASS_WEIGHT_MODES: Final[frozenset[str]] = frozenset({"none", "sqrt_inv", "inv", "effective"})
VALID_AMP_DTYPES: Final[frozenset[str]] = frozenset({"float16", "bfloat16"})


@dataclass(slots=True)
class TrainingConfig:
    """Hyperparameters, paths, and runtime options for EfficientNet-B0 training."""

    # Data & output paths
    manifest_path: Path = DEFAULT_MANIFEST_PATH
    audit_report_path: Path = DEFAULT_AUDIT_REPORT_PATH
    repo_root: Path = REPO_ROOT
    output_dir: Path = DEFAULT_OUTPUT_DIR

    # Model & preprocessing
    arch: str = "efficientnet_b0"
    num_classes: int = 15
    pretrained: bool = True
    dropout: float = 0.3
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    pad_color: tuple[int, int, int] = DEFAULT_PAD_COLOR
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    # Hardware & dataloader (tuned conservatively for RTX 3050 6GB + Windows)
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    batch_size: int = 16
    grad_accum_steps: int = 1
    num_workers: int = 0
    pin_memory: bool = True
    use_amp: bool = True
    amp_dtype: str = "float16"

    # Two-stage transfer-learning schedule
    epochs: int = 20
    warmup_epochs: int = 3
    unfreeze_last_n_blocks: int | None = None  # None = unfreeze full feature extractor
    head_lr: float = 1e-3
    backbone_lr: float = 1e-4
    head_finetune_lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0

    # Loss & class imbalance handling
    class_weight_mode: str = "sqrt_inv"  # "none" | "sqrt_inv" | "inv" | "effective"
    effective_num_beta: float = 0.9999
    label_smoothing: float = 0.05

    # Augmentation toggles (applied to train split only)
    enable_augmentation: bool = True
    random_horizontal_flip_p: float = 0.5
    random_vertical_flip_p: float = 0.2
    random_rotation_deg: float = 15.0
    color_jitter_brightness: float = 0.15
    color_jitter_contrast: float = 0.15
    color_jitter_saturation: float = 0.15
    color_jitter_hue: float = 0.02

    # Model selection & early stopping (validation macro-F1 only)
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4

    # Reproducibility & checkpointing
    seed: int = 42
    deterministic: bool = True
    resume_path: Path | None = None

    def validate(self) -> None:
        """Validate configuration fields and fail fast on invalid settings."""
        if self.num_classes <= 1:
            raise ValueError(f"num_classes must be > 1, got {self.num_classes}.")
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError(f"image_size must be two positive ints (H, W), got {self.image_size}.")
        if len(self.pad_color) != 3 or any(not (0 <= c <= 255) for c in self.pad_color):
            raise ValueError(f"pad_color must be 3 ints in [0, 255], got {self.pad_color}.")
        if len(self.mean) != 3 or len(self.std) != 3 or any(s <= 0 for s in self.std):
            raise ValueError("mean and std must be 3-tuples with strictly positive std values.")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError(f"device must be 'auto', 'cuda', or 'cpu', got {self.device!r}.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}.")
        if self.grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be > 0, got {self.grad_accum_steps}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")
        if self.amp_dtype not in VALID_AMP_DTYPES:
            raise ValueError(f"amp_dtype must be one of {sorted(VALID_AMP_DTYPES)}, got {self.amp_dtype!r}.")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}.")
        if not (0 <= self.warmup_epochs <= self.epochs):
            raise ValueError(
                f"warmup_epochs ({self.warmup_epochs}) must be between 0 and epochs ({self.epochs})."
            )
        if self.unfreeze_last_n_blocks is not None and self.unfreeze_last_n_blocks <= 0:
            raise ValueError(
                f"unfreeze_last_n_blocks must be None or > 0, got {self.unfreeze_last_n_blocks}."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")
        if self.class_weight_mode not in VALID_CLASS_WEIGHT_MODES:
            raise ValueError(
                f"class_weight_mode must be one of {sorted(VALID_CLASS_WEIGHT_MODES)}, "
                f"got {self.class_weight_mode!r}."
            )
        if not (0.0 < self.effective_num_beta < 1.0):
            raise ValueError(
                f"effective_num_beta must be strictly in (0, 1), got {self.effective_num_beta}."
            )
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing}.")
        if self.early_stopping_patience <= 0:
            raise ValueError(
                f"early_stopping_patience must be > 0, got {self.early_stopping_patience}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a JSON-compatible dictionary."""
        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, Path):
                raw[key] = value.as_posix()
            elif isinstance(value, tuple):
                raw[key] = list(value)
        return raw
