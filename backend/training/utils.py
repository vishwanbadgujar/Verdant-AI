"""Reproducibility, class weighting, device selection, and checkpoint utilities."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .config import VALID_CLASS_WEIGHT_MODES


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def make_worker_init_fn(base_seed: int):
    """Build a picklable-style worker seeding function for PyTorch DataLoader."""

    def _init_worker(worker_id: int) -> None:
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_worker


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve the execution device from ``"auto"``, ``"cuda"``, or ``"cpu"``."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if device_pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {device_pref!r}.")


def compute_class_weights(
    class_counts: Sequence[int],
    mode: str = "sqrt_inv",
    effective_num_beta: float = 0.9999,
) -> torch.Tensor | None:
    """Compute class weights strictly from ``train`` split counts.

    Modes:
        - ``"none"``: Returns ``None`` (uniform unweighted cross-entropy).
        - ``"sqrt_inv"``: Square-root inverse-frequency weighting:
          ``w_c = sqrt(total / (num_classes * count_c))``, normalized to mean 1.0.
        - ``"inv"``: Standard inverse-frequency weighting:
          ``w_c = total / (num_classes * count_c)``, normalized to mean 1.0.
        - ``"effective"``: Effective-number weighting (Cui et al., CVPR 2019):
          ``w_c = (1 - beta) / (1 - beta ** count_c)``, normalized to mean 1.0.

    Returns:
        ``torch.float32`` tensor of shape ``(num_classes,)`` or ``None``.
    """
    if mode not in VALID_CLASS_WEIGHT_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_CLASS_WEIGHT_MODES)}, got {mode!r}.")
    if mode == "none":
        return None

    counts = np.asarray(class_counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("class_counts must be a non-empty 1D sequence of positive integers.")
    if np.any(counts <= 0):
        raise ValueError(f"All train class counts must be strictly positive, got {counts.tolist()}.")

    num_classes = float(counts.size)
    total = float(counts.sum())

    if mode == "sqrt_inv":
        weights = np.sqrt(total / (num_classes * counts))
    elif mode == "inv":
        weights = total / (num_classes * counts)
    elif mode == "effective":
        if not (0.0 < effective_num_beta < 1.0):
            raise ValueError(f"effective_num_beta must be in (0, 1), got {effective_num_beta}.")
        effective_num = 1.0 - np.power(effective_num_beta, counts)
        weights = (1.0 - effective_num_beta) / effective_num
    else:  # pragma: no cover - guarded by VALID_CLASS_WEIGHT_MODES
        raise ValueError(f"Unsupported class weight mode: {mode!r}")

    # Normalize so mean weight equals 1.0, keeping loss magnitude stable across modes.
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def save_json(data: Mapping[str, Any] | Sequence[Any], path: Path) -> None:
    """Write JSON data cleanly with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_history_csv(history: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Persist per-epoch training history rows as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    fieldnames = list(history[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def capture_rng_state(dataloader_generator: torch.Generator | None = None) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and optional DataLoader RNG states."""
    cuda_states: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        cuda_states = [s.detach().cpu().clone() for s in torch.cuda.get_rng_state_all()]

    gen_state: torch.Tensor | None = None
    if dataloader_generator is not None:
        gen_state = dataloader_generator.get_state().detach().cpu().clone()

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().detach().cpu().clone(),
        "torch_cuda": cuda_states,
        "dataloader_generator": gen_state,
    }


def restore_rng_state(
    rng_state: Mapping[str, Any],
    dataloader_generator: torch.Generator | None = None,
) -> None:
    """Restore RNG states previously saved by :func:`capture_rng_state`.

    Ensures PyTorch RNG state tensors are moved to CPU ``uint8`` ByteTensors as
    required by ``torch.set_rng_state`` and ``torch.cuda.set_rng_state_all``.
    """
    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])
    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])
    if rng_state.get("torch_cpu") is not None:
        cpu_state = torch.as_tensor(rng_state["torch_cpu"], dtype=torch.uint8).cpu()
        torch.set_rng_state(cpu_state)
    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        restored = [torch.as_tensor(s, dtype=torch.uint8).cpu() for s in cuda_states]
        if len(restored) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(restored)
    gen_state = rng_state.get("dataloader_generator")
    if gen_state is not None and dataloader_generator is not None:
        dataloader_generator.set_state(torch.as_tensor(gen_state, dtype=torch.uint8).cpu())


def save_checkpoint(payload: Mapping[str, Any], path: Path) -> None:
    """Atomically save a PyTorch checkpoint via a same-directory temp file and ``os.replace``.

    Prevents partially written or corrupted checkpoints if execution is interrupted
    mid-write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(dict(payload), tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a PyTorch checkpoint dict."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict at {path}, got {type(checkpoint).__name__}.")
    return checkpoint


def format_vram_mb(device: torch.device) -> float:
    """Return peak allocated CUDA VRAM in MB (0.0 when running on CPU)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
