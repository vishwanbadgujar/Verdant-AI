"""Standalone offline OOD detection benchmarking & calibration script for VERDANT AI.

Evaluates 7 post-hoc scoring methods on the frozen EfficientNet-B0 checkpoint
(``best_model.pt``) without modifying weights, live inference code, manifests,
or accessing the held-out ``test`` split:

  - ``msp``: Maximum Softmax Probability
  - ``energy``: LogSumExp raw logit score (negative Energy, T=1.0)
  - ``mahalanobis``: Class-conditional Mahalanobis distance (shrunk shared covariance)
  - ``relative_mahalanobis``: Relative Mahalanobis Distance (RMD; subtracts global Gaussian)
  - ``knn_5`` / ``knn_10`` / ``knn_20``: Cosine similarity to k-th nearest train embedding
  - ``vim``: Virtual-logit Matching (residual feature subspace norm + Energy)

All detectors are fitted strictly on ``train`` embeddings/logits and thresholds
are calibrated strictly on the ID ``val`` split (95% and 99% ID TPR). Near-OOD
uses the 23 unused PlantVillage classes (checked for zero SHA-256 overlap with
ID train/val). Far-OOD sanity checks include local non-plant images plus clearly
labeled synthetic controls.

Outputs are written separately under ``backend/artifacts/ood_benchmark/``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from typing import Any, Final

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
BACKEND_DIR: Final[Path] = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.preprocessing_service import preprocess_image  # noqa: E402
from training.model import build_efficientnet_b0  # noqa: E402
from training.utils import format_vram_mb, load_checkpoint, resolve_device, save_json  # noqa: E402

DEFAULT_CHECKPOINT: Final[Path] = BACKEND_DIR / "artifacts" / "efficientnet_b0_mvp15" / "best_model.pt"
DEFAULT_MANIFEST: Final[Path] = BACKEND_DIR / "data" / "processed" / "mvp_15_model_ready_manifest.csv"
DEFAULT_RAW_DIR: Final[Path] = BACKEND_DIR / "data" / "raw" / "plantvillage" / "raw" / "color"
DEFAULT_OUTPUT_DIR: Final[Path] = BACKEND_DIR / "artifacts" / "ood_benchmark"

SUPPORTED_EXTS: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
SHRINKAGE_LAMBDA: Final[float] = 0.05
VIM_SUBSPACE_DIM: Final[int] = 512
KNN_KS: Final[tuple[int, ...]] = (5, 10, 20)
BATCH_SIZE: Final[int] = 64
SEED: Final[int] = 42


@dataclass(frozen=True, slots=True)
class ImageEntry:
    path: Path
    label: str
    sha256: str


class BytesOrPathDataset(Dataset[tuple[torch.Tensor, int]]):
    """Loads images using exact ``preprocessing_service.preprocess_image`` + checkpoint norm."""

    def __init__(
        self,
        entries: list[ImageEntry],
        image_size: tuple[int, int],
        pad_color: tuple[int, int, int],
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
    ) -> None:
        self.entries = entries
        self.image_size = image_size
        self.pad_color = pad_color
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        raw = self.entries[index].path.read_bytes()
        arr = preprocess_image(
            raw,
            target_size=self.image_size,
            pad_color=self.pad_color,
            channel_first=True,
        )
        tensor = self.normalize(torch.from_numpy(arr))
        return tensor, index


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_id_splits_no_test(
    manifest_path: Path,
    class_to_index: dict[str, int],
) -> tuple[list[ImageEntry], list[int], list[ImageEntry], set[str]]:
    """Load strictly ``train`` and ``val`` rows. Never touches ``test`` rows or files."""
    train_entries: list[ImageEntry] = []
    train_labels: list[int] = []
    val_entries: list[ImageEntry] = []
    id_hashes: set[str] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = (row.get("split") or "").strip()
            if split not in ("train", "val"):
                # Explicitly skip "test" and any excluded rows without touching files.
                continue

            rel_path = (row.get("image_path") or "").strip()
            label = (row.get("label") or "").strip()
            digest = (row.get("sha256") or "").strip()
            abs_path = REPO_ROOT / rel_path
            id_hashes.add(digest)

            entry = ImageEntry(path=abs_path, label=label, sha256=digest)
            if split == "train":
                train_entries.append(entry)
                train_labels.append(class_to_index[label])
            else:
                val_entries.append(entry)

    return train_entries, train_labels, val_entries, id_hashes


def load_near_ood_plantvillage(
    raw_dir: Path,
    id_classes: set[str],
    id_hashes: set[str],
) -> tuple[list[ImageEntry], dict[str, int]]:
    """Scan all non-MVP PlantVillage classes and exclude any SHA-256 overlapping ID train/val."""
    ood_entries: list[ImageEntry] = []
    seen_ood_hashes: set[str] = set()
    overlap_with_id = 0
    internal_ood_dups = 0
    unreadable = 0

    for class_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        if class_dir.name in id_classes:
            continue
        for file_path in sorted(p for p in class_dir.rglob("*") if p.is_file()):
            if file_path.suffix.lower() not in SUPPORTED_EXTS:
                continue
            try:
                raw = file_path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
            except OSError:
                unreadable += 1
                continue

            if digest in id_hashes:
                overlap_with_id += 1
                continue
            if digest in seen_ood_hashes:
                internal_ood_dups += 1
                continue
            seen_ood_hashes.add(digest)
            ood_entries.append(ImageEntry(path=file_path, label=class_dir.name, sha256=digest))

    stats = {
        "unique_near_ood_images": len(ood_entries),
        "overlap_excluded_vs_id_train_val": overlap_with_id,
        "internal_near_ood_duplicates_excluded": internal_ood_dups,
        "unreadable_files_skipped": unreadable,
    }
    return ood_entries, stats


def build_far_ood_tensors(
    image_size: tuple[int, int],
    pad_color: tuple[int, int, int],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    seed: int = SEED,
) -> tuple[list[tuple[str, str, torch.Tensor]], dict[str, Any]]:
    """Prepare local real non-plant images + clearly labeled synthetic far-OOD controls."""
    norm = transforms.Normalize(mean=mean, std=std)
    items: list[tuple[str, str, torch.Tensor]] = []

    def _encode_and_prep(img: Image.Image) -> torch.Tensor:
        buf = BytesIO()
        img.save(buf, format="PNG")
        arr = preprocess_image(buf.getvalue(), target_size=image_size, pad_color=pad_color, channel_first=True)
        return norm(torch.from_numpy(arr))

    # Real local non-plant images found in repo (public/avatar.jpg is a portrait photo).
    real_paths = [REPO_ROOT / "public" / "avatar.jpg"]
    real_loaded = 0
    for p in real_paths:
        if p.is_file():
            arr = preprocess_image(p.read_bytes(), target_size=image_size, pad_color=pad_color, channel_first=True)
            items.append(("real_non_plant", p.relative_to(REPO_ROOT).as_posix(), norm(torch.from_numpy(arr))))
            real_loaded += 1

    # Synthetic far-OOD controls (sanity check only; NOT sufficient by themselves).
    rng = np.random.default_rng(seed)
    h, w = image_size
    for i in range(10):
        noise = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        items.append(("synthetic_noise", f"gaussian_noise_{i}", _encode_and_prep(Image.fromarray(noise))))

    solid_colors = [
        ("white", (255, 255, 255)),
        ("black", (0, 0, 0)),
        ("gray", (128, 128, 128)),
        ("red", (220, 40, 40)),
        ("blue", (40, 80, 220)),
        ("green_solid", (40, 180, 60)),
        ("yellow_solid", (230, 220, 50)),
        ("purple", (150, 40, 180)),
        ("orange", (240, 130, 30)),
        ("cyan", (30, 200, 210)),
    ]
    for name, color in solid_colors:
        items.append(("synthetic_solid", name, _encode_and_prep(Image.new("RGB", (w, h), color=color))))

    # Checkerboard & gradient patterns
    yy, xx = np.mgrid[0:h, 0:w]
    for block in (8, 16, 32):
        chk = (((xx // block) + (yy // block)) % 2 * 255).astype(np.uint8)
        rgb = np.stack([chk, chk, chk], axis=-1)
        items.append(("synthetic_pattern", f"checkerboard_{block}", _encode_and_prep(Image.fromarray(rgb))))
    grad_x = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    grad_y = np.tile(np.linspace(0, 255, h, dtype=np.uint8)[:, None], (1, w))
    grad_rgb = np.stack([grad_x, grad_y, 255 - grad_x], axis=-1)
    items.append(("synthetic_pattern", "rgb_gradient", _encode_and_prep(Image.fromarray(grad_rgb))))

    meta = {
        "real_non_plant_count": real_loaded,
        "synthetic_control_count": len(items) - real_loaded,
        "real_non_plant_sources": [name for kind, name, _ in items if kind == "real_non_plant"],
        "warning": (
            "Only 1 local real non-plant image (public/avatar.jpg) exists in this repository. "
            "Synthetic controls are sanity checks only and are NOT sufficient far-OOD validation."
        ),
    }
    return items, meta


@torch.inference_mode()
def extract_embeddings_and_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass extraction of 1280-d penultimate embeddings and 15-d raw logits."""
    embs: list[np.ndarray] = []
    logits_list: list[np.ndarray] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                feat = model.avgpool(model.features(images)).flatten(1)
                logits = model.classifier(feat)
        else:
            feat = model.avgpool(model.features(images)).flatten(1)
            logits = model.classifier(feat)
        embs.append(feat.float().cpu().numpy())
        logits_list.append(logits.float().cpu().numpy())
    return np.concatenate(embs, axis=0), np.concatenate(logits_list, axis=0)


def _compute_msp(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return np.max(exp / np.sum(exp, axis=1, keepdims=True), axis=1)


def _compute_energy(logits: np.ndarray) -> np.ndarray:
    # Negative free energy (-E(x) = logsumexp(z)) so higher = more ID.
    m = np.max(logits, axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))).astype(np.float64)


def _shrink_covariance(cov: np.ndarray, lam: float = SHRINKAGE_LAMBDA) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply diagonal-scaled ridge shrinkage ``(1 - lam) * cov + lam * (tr(cov)/D) * I``."""
    d = cov.shape[0]
    mu_scale = float(np.trace(cov)) / float(d)
    cov_reg = (1.0 - lam) * cov + lam * mu_scale * np.eye(d, dtype=np.float64)
    min_eig = float(np.linalg.eigvalsh(cov_reg)[0])
    if min_eig <= 0.0:
        jitter = abs(min_eig) + 1e-6
        cov_reg += jitter * np.eye(d, dtype=np.float64)
        min_eig = float(np.linalg.eigvalsh(cov_reg)[0])
    precision = np.linalg.inv(cov_reg)
    return cov_reg, precision, min_eig


def fit_mahalanobis_and_rmd(
    train_emb: np.ndarray,
    train_labels: np.ndarray,
    num_classes: int,
    shrinkage_lambda: float = SHRINKAGE_LAMBDA,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit shared class-conditional Mahalanobis & Relative Mahalanobis strictly on ``train``."""
    x = train_emb.astype(np.float64)
    n, d = x.shape

    class_means = np.zeros((num_classes, d), dtype=np.float64)
    centered_within = np.empty_like(x)
    for c in range(num_classes):
        mask = train_labels == c
        class_means[c] = x[mask].mean(axis=0)
        centered_within[mask] = x[mask] - class_means[c]

    shared_cov = (centered_within.T @ centered_within) / float(n)
    _, shared_prec, min_eig_shared = _shrink_covariance(shared_cov, lam=shrinkage_lambda)

    global_mean = x.mean(axis=0)
    centered_global = x - global_mean
    global_cov = (centered_global.T @ centered_global) / float(n)
    _, global_prec, min_eig_global = _shrink_covariance(global_cov, lam=shrinkage_lambda)

    params = {
        "class_means": class_means.astype(np.float32),
        "shared_precision": shared_prec.astype(np.float32),
        "global_mean": global_mean.astype(np.float32),
        "global_precision": global_prec.astype(np.float32),
    }
    meta = {
        "regularization_method": "diagonal_scaled_ridge_shrinkage",
        "formula": "Sigma_reg = (1 - lambda) * Sigma + lambda * (trace(Sigma) / D) * I",
        "shrinkage_lambda": shrinkage_lambda,
        "shared_cov_min_eigenvalue_after_reg": min_eig_shared,
        "global_cov_min_eigenvalue_after_reg": min_eig_global,
        "embedding_dim": d,
        "num_train_samples": n,
    }
    return params, meta


def score_mahalanobis_and_rmd(
    emb: np.ndarray,
    params: dict[str, Any],
    device: torch.device,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute negative min Mahalanobis distance and negative RMD (higher = more ID)."""
    means = torch.from_numpy(params["class_means"]).to(device=device, dtype=torch.float32)  # (C, D)
    prec = torch.from_numpy(params["shared_precision"]).to(device=device, dtype=torch.float32)  # (D, D)
    g_mean = torch.from_numpy(params["global_mean"]).to(device=device, dtype=torch.float32)  # (D,)
    g_prec = torch.from_numpy(params["global_precision"]).to(device=device, dtype=torch.float32)  # (D, D)

    md_scores: list[np.ndarray] = []
    rmd_scores: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, emb.shape[0], chunk_size):
            x = torch.from_numpy(emb[start : start + chunk_size]).to(device=device, dtype=torch.float32)
            # Class-conditional squared Mahalanobis distances: (B, C)
            dists = []
            for c in range(means.size(0)):
                diff = x - means[c]
                d_c = (diff @ prec * diff).sum(dim=1)
                dists.append(d_c)
            dist_mat = torch.stack(dists, dim=1)
            min_md = dist_mat.min(dim=1).values

            # Background global squared Mahalanobis distance: (B,)
            g_diff = x - g_mean
            md_0 = (g_diff @ g_prec * g_diff).sum(dim=1)
            # Relative Mahalanobis: min_c (MD_c - MD_0) = min_c(MD_c) - MD_0
            rmd = min_md - md_0

            md_scores.append((-min_md).cpu().numpy())
            rmd_scores.append((-rmd).cpu().numpy())

    return np.concatenate(md_scores), np.concatenate(rmd_scores)


def fit_vim(
    train_emb: np.ndarray,
    train_logits: np.ndarray,
    classifier_weight: np.ndarray,
    classifier_bias: np.ndarray,
    subspace_dim: int = VIM_SUBSPACE_DIM,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit Virtual-logit Matching (ViM, Wang et al., CVPR 2022) strictly on ``train``."""
    w = classifier_weight.astype(np.float64)
    b = classifier_bias.astype(np.float64)
    u = -np.linalg.pinv(w) @ b  # Principal origin (D,)

    centered = train_emb.astype(np.float64) - u[None, :]
    cov = (centered.T @ centered) / float(centered.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Ascending order from eigh -> principal subspace is last subspace_dim cols; residual is first D - subspace_dim.
    d = eigvecs.shape[0]
    res_dim = d - subspace_dim
    residual_proj = eigvecs[:, :res_dim]  # (D, D - D0)

    v_train = np.linalg.norm(centered @ residual_proj, axis=1)
    max_logit_train = float(np.mean(np.max(train_logits.astype(np.float64), axis=1)))
    alpha = max_logit_train / float(np.mean(v_train))

    explained_ratio = float(eigvals[-subspace_dim:].sum() / eigvals.sum())
    params = {
        "origin_u": u.astype(np.float32),
        "residual_proj": residual_proj.astype(np.float32),
        "alpha": np.float32(alpha),
    }
    meta = {
        "principal_subspace_dim": subspace_dim,
        "residual_subspace_dim": res_dim,
        "principal_variance_explained": round(explained_ratio, 6),
        "alpha": round(alpha, 6),
    }
    return params, meta


def score_vim(
    emb: np.ndarray,
    logits: np.ndarray,
    params: dict[str, Any],
    device: torch.device,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Compute ViM score = Energy(logits) - alpha * ||R^T (f - u)||_2 (higher = more ID)."""
    u = torch.from_numpy(params["origin_u"]).to(device=device, dtype=torch.float32)
    r = torch.from_numpy(params["residual_proj"]).to(device=device, dtype=torch.float32)
    alpha = float(params["alpha"])
    energy = _compute_energy(logits)

    v_norms: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, emb.shape[0], chunk_size):
            x = torch.from_numpy(emb[start : start + chunk_size]).to(device=device, dtype=torch.float32)
            v = torch.linalg.norm((x - u) @ r, dim=1)
            v_norms.append(v.cpu().numpy())

    return (energy - alpha * np.concatenate(v_norms)).astype(np.float64)


def score_knn_cosine(
    emb: np.ndarray,
    bank_norm_t: torch.Tensor,
    ks: tuple[int, ...] = KNN_KS,
    device: torch.device = torch.device("cuda"),
    chunk_size: int = 512,
) -> dict[int, np.ndarray]:
    """Compute k-th nearest cosine similarity for each ``k`` (higher = more ID)."""
    max_k = max(ks)
    out: dict[int, list[np.ndarray]] = {k: [] for k in ks}
    bank_dtype = bank_norm_t.dtype

    with torch.inference_mode():
        for start in range(0, emb.shape[0], chunk_size):
            q = torch.from_numpy(emb[start : start + chunk_size]).to(device=device, dtype=torch.float32)
            q = torch.nn.functional.normalize(q, p=2, dim=1).to(dtype=bank_dtype)
            sims = q @ bank_norm_t  # (B, N_train)
            topk_vals, _ = torch.topk(sims.float(), k=max_k, dim=1, largest=True, sorted=True)
            topk_np = topk_vals.cpu().numpy()
            for k in ks:
                out[k].append(topk_np[:, k - 1])

    return {k: np.concatenate(parts).astype(np.float64) for k, parts in out.items()}


def compute_auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Exact AUROC (ID=1, OOD=0) via Mann-Whitney U rank statistic with tie averaging."""
    n_id = len(id_scores)
    n_ood = len(ood_scores)
    combined = np.concatenate([id_scores, ood_scores]).astype(np.float64)
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]

    # Assign average ranks (1-based) to tied values.
    ranks = np.empty_like(sorted_vals, dtype=np.float64)
    i = 0
    n = len(sorted_vals)
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    id_rank_sum = float(inv_ranks[:n_id].sum())
    u_stat = id_rank_sum - (n_id * (n_id + 1)) / 2.0
    return float(u_stat / (n_id * n_ood))


def evaluate_method(
    name: str,
    id_val_scores: np.ndarray,
    near_ood_scores: np.ndarray,
    near_ood_labels: list[str],
    far_ood_scores: np.ndarray,
    far_ood_kinds: list[str],
) -> dict[str, Any]:
    """Calibrate thresholds strictly on ID ``val`` and compute all OOD metrics."""
    # Higher score = more ID. Threshold rejects score < threshold.
    thr_95 = float(np.quantile(id_val_scores, 0.05))
    thr_99 = float(np.quantile(id_val_scores, 0.01))

    id_rej_95 = float(np.mean(id_val_scores < thr_95))
    id_rej_99 = float(np.mean(id_val_scores < thr_99))

    near_auroc = compute_auroc(id_val_scores, near_ood_scores)
    near_rej_95 = float(np.mean(near_ood_scores < thr_95))
    near_fpr_95 = 1.0 - near_rej_95
    near_rej_99 = float(np.mean(near_ood_scores < thr_99))

    labels_arr = np.asarray(near_ood_labels)

    def _subset_rates(mask: np.ndarray) -> dict[str, Any]:
        sub = near_ood_scores[mask]
        return {
            "count": int(mask.sum()),
            "auroc": round(compute_auroc(id_val_scores, sub), 6),
            "rejection_rate_at_95_id_tpr": round(float(np.mean(sub < thr_95)), 6),
            "rejection_rate_at_99_id_tpr": round(float(np.mean(sub < thr_99)), 6),
        }

    focus_groups = {
        "Grape___healthy": _subset_rates(labels_arr == "Grape___healthy"),
        "All_Grape": _subset_rates(np.char.startswith(labels_arr, "Grape___")),
        "Apple": _subset_rates(np.char.startswith(labels_arr, "Apple___")),
        "Corn": _subset_rates(np.char.startswith(labels_arr, "Corn_(maize)___")),
        "Peach": _subset_rates(np.char.startswith(labels_arr, "Peach___")),
    }

    per_class: dict[str, dict[str, Any]] = {}
    for cls in sorted(set(near_ood_labels)):
        per_class[cls] = _subset_rates(labels_arr == cls)

    far_kinds_arr = np.asarray(far_ood_kinds)
    far_breakdown: dict[str, dict[str, Any]] = {}
    for kind in sorted(set(far_ood_kinds)):
        sub = far_ood_scores[far_kinds_arr == kind]
        far_breakdown[kind] = {
            "count": int(sub.size),
            "rejection_rate_at_95_id_tpr": round(float(np.mean(sub < thr_95)), 6),
            "rejection_rate_at_99_id_tpr": round(float(np.mean(sub < thr_99)), 6),
        }

    return {
        "method": name,
        "thresholds_calibrated_on_id_val": {
            "threshold_95_id_tpr": round(thr_95, 6),
            "threshold_99_id_tpr": round(thr_99, 6),
        },
        "id_val": {
            "count": int(len(id_val_scores)),
            "rejection_rate_at_95_id_tpr": round(id_rej_95, 6),
            "rejection_rate_at_99_id_tpr": round(id_rej_99, 6),
        },
        "near_ood_all_23_classes": {
            "count": int(len(near_ood_scores)),
            "auroc": round(near_auroc, 6),
            "fpr_at_95_id_tpr": round(near_fpr_95, 6),
            "rejection_rate_at_95_id_tpr": round(near_rej_95, 6),
            "rejection_rate_at_99_id_tpr": round(near_rej_99, 6),
        },
        "focus_groups": focus_groups,
        "far_ood_sanity_checks": far_breakdown,
        "per_class_near_ood": per_class,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# VERDANT AI — Post-Hoc OOD Benchmark Report (Step 1)",
        "",
        f"- **Checkpoint (frozen, unmodified):** `{report['config']['checkpoint_path']}`",
        f"- **Device:** `{report['device']}`",
        f"- **ID `train` (fit only):** {report['dataset_counts']['id_train']:,} images",
        f"- **ID `val` (threshold calibration only):** {report['dataset_counts']['id_val']:,} images",
        f"- **Held-out `test` split:** **NOT ACCESSED**",
        f"- **Near-OOD (23 unused PlantVillage classes):** {report['near_ood_audit']['unique_near_ood_images']:,} unique images "
        f"(excluded overlap vs ID: `{report['near_ood_audit']['overlap_excluded_vs_id_train_val']}`, "
        f"internal dups: `{report['near_ood_audit']['internal_near_ood_duplicates_excluded']}`)",
        f"- **Mahalanobis/RMD regularization:** `{report['mahalanobis_meta']['regularization_method']}` "
        f"(`lambda={report['mahalanobis_meta']['shrinkage_lambda']}`, "
        f"`{report['mahalanobis_meta']['formula']}`)",
        f"- **ViM subspace:** `D0={report['vim_meta']['principal_subspace_dim']}`, "
        f"residual=`{report['vim_meta']['residual_subspace_dim']}`, "
        f"variance explained=`{report['vim_meta']['principal_variance_explained']:.4f}`",
        "",
        "> **Far-OOD Warning:** " + report["far_ood_audit"]["warning"],
        "",
        "## Overall Near-OOD Comparison (All 23 Unused PlantVillage Classes)",
        "",
        "| Method | AUROC ↑ | FPR@95%TPR ↓ | Near-OOD Reject @95% | Near-OOD Reject @99% | ID Val Reject @95% |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report["methods"]:
        n = m["near_ood_all_23_classes"]
        idv = m["id_val"]
        lines.append(
            f"| `{m['method']}` | {n['auroc']:.4f} | {n['fpr_at_95_id_tpr']*100:.2f}% | "
            f"{n['rejection_rate_at_95_id_tpr']*100:.2f}% | {n['rejection_rate_at_99_id_tpr']*100:.2f}% | "
            f"{idv['rejection_rate_at_95_id_tpr']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## Focus Group Rejection Rates @ 95% ID TPR",
        "",
        "| Method | `Grape___healthy` | All Grape | Apple | Corn | Peach |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in report["methods"]:
        fg = m["focus_groups"]
        lines.append(
            f"| `{m['method']}` | {fg['Grape___healthy']['rejection_rate_at_95_id_tpr']*100:.2f}% | "
            f"{fg['All_Grape']['rejection_rate_at_95_id_tpr']*100:.2f}% | "
            f"{fg['Apple']['rejection_rate_at_95_id_tpr']*100:.2f}% | "
            f"{fg['Corn']['rejection_rate_at_95_id_tpr']*100:.2f}% | "
            f"{fg['Peach']['rejection_rate_at_95_id_tpr']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## Focus Group Rejection Rates @ 99% ID TPR",
        "",
        "| Method | `Grape___healthy` | All Grape | Apple | Corn | Peach |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in report["methods"]:
        fg = m["focus_groups"]
        lines.append(
            f"| `{m['method']}` | {fg['Grape___healthy']['rejection_rate_at_99_id_tpr']*100:.2f}% | "
            f"{fg['All_Grape']['rejection_rate_at_99_id_tpr']*100:.2f}% | "
            f"{fg['Apple']['rejection_rate_at_99_id_tpr']*100:.2f}% | "
            f"{fg['Corn']['rejection_rate_at_99_id_tpr']*100:.2f}% | "
            f"{fg['Peach']['rejection_rate_at_99_id_tpr']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## Far-OOD Sanity Checks @ 95% ID TPR *(NOT sufficient validation alone)*",
        "",
        "| Method | `real_non_plant` (1 img) | `synthetic_noise` (10) | `synthetic_solid` (10) | `synthetic_pattern` (4) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for m in report["methods"]:
        fb = m["far_ood_sanity_checks"]
        lines.append(
            f"| `{m['method']}` | "
            f"{fb.get('real_non_plant', {}).get('rejection_rate_at_95_id_tpr', 0)*100:.1f}% | "
            f"{fb.get('synthetic_noise', {}).get('rejection_rate_at_95_id_tpr', 0)*100:.1f}% | "
            f"{fb.get('synthetic_solid', {}).get('rejection_rate_at_95_id_tpr', 0)*100:.1f}% | "
            f"{fb.get('synthetic_pattern', {}).get('rejection_rate_at_95_id_tpr', 0)*100:.1f}% |"
        )

    best = report["recommended_method"]
    lines.extend([
        "",
        "## Per-Class Near-OOD Rejection Rates (Best Method: `" + best + "`)",
        "",
        "| Class | Count | AUROC | Reject @95% ID TPR | Reject @99% ID TPR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    best_obj = next(m for m in report["methods"] if m["method"] == best)
    for cls, stats in best_obj["per_class_near_ood"].items():
        lines.append(
            f"| `{cls}` | {stats['count']:,} | {stats['auroc']:.4f} | "
            f"{stats['rejection_rate_at_95_id_tpr']*100:.2f}% | {stats['rejection_rate_at_99_id_tpr']*100:.2f}% |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    t0 = time.perf_counter()
    device = resolve_device("cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ckpt = load_checkpoint(DEFAULT_CHECKPOINT, map_location="cpu")
    class_to_index: dict[str, int] = dict(ckpt["class_to_index"])
    num_classes = int(ckpt["num_classes"])
    image_size = (int(ckpt["image_size"][0]), int(ckpt["image_size"][1]))
    pad_color = (int(ckpt["pad_color"][0]), int(ckpt["pad_color"][1]), int(ckpt["pad_color"][2]))
    mean = tuple(float(v) for v in ckpt["normalization"]["mean"])
    std = tuple(float(v) for v in ckpt["normalization"]["std"])
    dropout = float((ckpt.get("config") or {}).get("dropout", 0.3))

    model = build_efficientnet_b0(num_classes=num_classes, pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    clf_w = model.classifier[-1].weight.detach().cpu().numpy()
    clf_b = model.classifier[-1].bias.detach().cpu().numpy()

    print("Loading ID train/val splits (test split untouched)...")
    train_entries, train_labels, val_entries, id_hashes = load_id_splits_no_test(
        DEFAULT_MANIFEST, class_to_index
    )
    print(f"ID train: {len(train_entries):,} | ID val: {len(val_entries):,}")

    print("Scanning 23 unused PlantVillage classes for Near-OOD and checking SHA-256 overlap...")
    near_ood_entries, near_ood_audit = load_near_ood_plantvillage(
        DEFAULT_RAW_DIR, set(class_to_index.keys()), id_hashes
    )
    print(f"Near-OOD audit: {near_ood_audit}")

    far_items, far_ood_audit = build_far_ood_tensors(image_size, pad_color, mean, std, seed=SEED)
    far_kinds = [k for k, _, _ in far_items]
    far_tensors = torch.stack([t for _, _, t in far_items], dim=0)

    def _loader(entries: list[ImageEntry]) -> DataLoader:
        ds = BytesOrPathDataset(entries, image_size, pad_color, mean, std)  # type: ignore[arg-type]
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    t_ext = time.perf_counter()
    print("Extracting train embeddings & logits...")
    train_emb, train_logits = extract_embeddings_and_logits(model, _loader(train_entries), device, use_bf16=True)
    print("Extracting val embeddings & logits...")
    val_emb, val_logits = extract_embeddings_and_logits(model, _loader(val_entries), device, use_bf16=True)
    print("Extracting Near-OOD embeddings & logits...")
    near_emb, near_logits = extract_embeddings_and_logits(model, _loader(near_ood_entries), device, use_bf16=True)

    with torch.inference_mode():
        ft = far_tensors.to(device)
        far_feat = model.avgpool(model.features(ft)).flatten(1)
        far_log = model.classifier(far_feat)
        far_emb = far_feat.float().cpu().numpy()
        far_logits = far_log.float().cpu().numpy()
    print(f"Feature extraction complete in {time.perf_counter() - t_ext:.1f}s")

    # Fit detectors strictly on train embeddings/logits.
    train_labels_arr = np.asarray(train_labels, dtype=np.int64)
    print("Fitting Mahalanobis & RMD (diagonal-scaled ridge shrinkage)...")
    md_params, md_meta = fit_mahalanobis_and_rmd(train_emb, train_labels_arr, num_classes, SHRINKAGE_LAMBDA)
    print("Fitting ViM...")
    vim_params, vim_meta = fit_vim(train_emb, train_logits, clf_w, clf_b, VIM_SUBSPACE_DIM)

    print("Building L2-normalized k-NN embedding bank (float16)...")
    bank_t = torch.nn.functional.normalize(torch.from_numpy(train_emb), p=2, dim=1).to(
        device=device, dtype=torch.float16
    )
    bank_t_transposed = bank_t.T.contiguous()

    # Score all splits (higher = more ID).
    scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    scores["msp"] = (_compute_msp(val_logits), _compute_msp(near_logits), _compute_msp(far_logits))
    scores["energy"] = (_compute_energy(val_logits), _compute_energy(near_logits), _compute_energy(far_logits))

    val_md, val_rmd = score_mahalanobis_and_rmd(val_emb, md_params, device)
    near_md, near_rmd = score_mahalanobis_and_rmd(near_emb, md_params, device)
    far_md, far_rmd = score_mahalanobis_and_rmd(far_emb, md_params, device)
    scores["mahalanobis"] = (val_md, near_md, far_md)
    scores["relative_mahalanobis"] = (val_rmd, near_rmd, far_rmd)

    scores["vim"] = (
        score_vim(val_emb, val_logits, vim_params, device),
        score_vim(near_emb, near_logits, vim_params, device),
        score_vim(far_emb, far_logits, vim_params, device),
    )

    knn_val = score_knn_cosine(val_emb, bank_t_transposed, KNN_KS, device)
    knn_near = score_knn_cosine(near_emb, bank_t_transposed, KNN_KS, device)
    knn_far = score_knn_cosine(far_emb, bank_t_transposed, KNN_KS, device)
    for k in KNN_KS:
        scores[f"knn_{k}"] = (knn_val[k], knn_near[k], knn_far[k])

    near_labels = [e.label for e in near_ood_entries]
    method_order = ["msp", "energy", "mahalanobis", "relative_mahalanobis", "vim", "knn_5", "knn_10", "knn_20"]
    method_results = [
        evaluate_method(
            name=name,
            id_val_scores=scores[name][0],
            near_ood_scores=scores[name][1],
            near_ood_labels=near_labels,
            far_ood_scores=scores[name][2],
            far_ood_kinds=far_kinds,
        )
        for name in method_order
    ]

    best_method = max(
        method_results,
        key=lambda m: (m["near_ood_all_23_classes"]["auroc"], -m["near_ood_all_23_classes"]["fpr_at_95_id_tpr"]),
    )["method"]

    # Save everything separately under backend/artifacts/ood_benchmark/.
    detectors_dir = DEFAULT_OUTPUT_DIR / "detectors"
    detectors_dir.mkdir(parents=True, exist_ok=True)

    thr_map = {m["method"]: m["thresholds_calibrated_on_id_val"] for m in method_results}
    np.savez_compressed(
        detectors_dir / "mahalanobis_rmd.npz",
        class_means=md_params["class_means"],
        shared_precision=md_params["shared_precision"],
        global_mean=md_params["global_mean"],
        global_precision=md_params["global_precision"],
        md_thr_95=np.float32(thr_map["mahalanobis"]["threshold_95_id_tpr"]),
        md_thr_99=np.float32(thr_map["mahalanobis"]["threshold_99_id_tpr"]),
        rmd_thr_95=np.float32(thr_map["relative_mahalanobis"]["threshold_95_id_tpr"]),
        rmd_thr_99=np.float32(thr_map["relative_mahalanobis"]["threshold_99_id_tpr"]),
    )
    np.savez_compressed(
        detectors_dir / "vim_detector.npz",
        origin_u=vim_params["origin_u"],
        residual_proj=vim_params["residual_proj"],
        alpha=vim_params["alpha"],
        thr_95=np.float32(thr_map["vim"]["threshold_95_id_tpr"]),
        thr_99=np.float32(thr_map["vim"]["threshold_99_id_tpr"]),
    )
    torch.save(
        {
            "bank_norm_fp16": bank_t.cpu(),
            "ks": list(KNN_KS),
            "thresholds": {f"knn_{k}": thr_map[f"knn_{k}"] for k in KNN_KS},
            "embedding_dim": int(bank_t.size(1)),
            "num_train_samples": int(bank_t.size(0)),
        },
        detectors_dir / "knn_bank_fp16.pt",
    )
    save_json(
        {"msp": thr_map["msp"], "energy": thr_map["energy"]},
        detectors_dir / "msp_energy_thresholds.json",
    )

    config_snapshot = {
        "checkpoint_path": DEFAULT_CHECKPOINT.relative_to(REPO_ROOT).as_posix(),
        "manifest_path": DEFAULT_MANIFEST.relative_to(REPO_ROOT).as_posix(),
        "raw_plantvillage_dir": DEFAULT_RAW_DIR.relative_to(REPO_ROOT).as_posix(),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "shrinkage_lambda": SHRINKAGE_LAMBDA,
        "vim_subspace_dim": VIM_SUBSPACE_DIM,
        "knn_ks": list(KNN_KS),
        "test_split_accessed": False,
        "threshold_calibration_split": "val (ID only)",
        "fit_split": "train (ID only)",
    }
    save_json(config_snapshot, DEFAULT_OUTPUT_DIR / "benchmark_config.json")

    report: dict[str, Any] = {
        "config": config_snapshot,
        "device": f"{device} ({torch.cuda.get_device_name(device)})",
        "peak_gpu_memory_mb": format_vram_mb(device),
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "dataset_counts": {
            "id_train": len(train_entries),
            "id_val": len(val_entries),
            "test_split_accessed": False,
        },
        "near_ood_audit": near_ood_audit,
        "far_ood_audit": far_ood_audit,
        "mahalanobis_meta": md_meta,
        "vim_meta": vim_meta,
        "recommended_method": best_method,
        "methods": method_results,
    }
    save_json(report, DEFAULT_OUTPUT_DIR / "ood_benchmark_report.json")
    (DEFAULT_OUTPUT_DIR / "ood_benchmark_report.md").write_text(render_markdown_report(report), encoding="utf-8")

    print("\n=== OOD BENCHMARK SUMMARY ===")
    for m in method_results:
        n = m["near_ood_all_23_classes"]
        fg = m["focus_groups"]
        print(
            f"{m['method']:22s} | AUROC={n['auroc']:.4f} FPR@95={n['fpr_at_95_id_tpr']*100:5.2f}% | "
            f"GrapeH={fg['Grape___healthy']['rejection_rate_at_95_id_tpr']*100:5.2f}% "
            f"GrapeAll={fg['All_Grape']['rejection_rate_at_95_id_tpr']*100:5.2f}% "
            f"Apple={fg['Apple']['rejection_rate_at_95_id_tpr']*100:5.2f}% "
            f"Corn={fg['Corn']['rejection_rate_at_95_id_tpr']*100:5.2f}% "
            f"Peach={fg['Peach']['rejection_rate_at_95_id_tpr']*100:5.2f}%"
        )
    print(f"\nBest method by Near-OOD AUROC: {best_method}")
    print(f"Peak VRAM: {report['peak_gpu_memory_mb']:.2f} MB | Runtime: {report['total_runtime_s']:.1f}s")
    print(f"Outputs saved under: {DEFAULT_OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
