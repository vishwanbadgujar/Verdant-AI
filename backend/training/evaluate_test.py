"""One-time formal held-out test-split evaluation script for VERDANT AI.

Strictly evaluates ONLY rows where ``split == "test"`` from
``backend/data/processed/mvp_15_model_ready_manifest.csv`` using
``backend/artifacts/efficientnet_b0_mvp15/best_model.pt`` with zero
augmentation, ``model.eval()``, and ``torch.inference_mode()``.

Writes separate outputs under ``backend/artifacts/efficientnet_b0_mvp15/test_evaluation/``
without modifying any existing training artifacts or model weights.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Final

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
BACKEND_DIR: Final[Path] = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.preprocessing_service import preprocess_image  # noqa: E402
from training.metrics import compute_classification_metrics  # noqa: E402
from training.model import build_efficientnet_b0  # noqa: E402
from training.utils import format_vram_mb, load_checkpoint, resolve_device, save_json  # noqa: E402

EXPECTED_TEST_COUNT: Final[int] = 3414
DEFAULT_CHECKPOINT: Final[Path] = BACKEND_DIR / "artifacts" / "efficientnet_b0_mvp15" / "best_model.pt"
DEFAULT_MANIFEST: Final[Path] = BACKEND_DIR / "data" / "processed" / "mvp_15_model_ready_manifest.csv"
DEFAULT_OUTPUT_DIR: Final[Path] = BACKEND_DIR / "artifacts" / "efficientnet_b0_mvp15" / "test_evaluation"


@dataclass(frozen=True, slots=True)
class TestSample:
    """Single held-out test image sample."""

    image_path: Path
    relative_path: str
    label: str
    class_index: int
    sha256: str


class TestOnlyDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Deterministic evaluation dataset using exact checkpoint preprocessing metadata."""

    def __init__(
        self,
        samples: list[TestSample],
        image_size: tuple[int, int],
        pad_color: tuple[int, int, int],
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.pad_color = pad_color
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        sample = self.samples[index]
        raw_bytes = sample.image_path.read_bytes()
        arr = preprocess_image(
            raw_bytes,
            target_size=self.image_size,
            pad_color=self.pad_color,
            channel_first=True,
        )
        tensor = self.normalize(torch.from_numpy(arr))
        return tensor, sample.class_index, sample.relative_path


def load_test_samples(
    manifest_path: Path,
    class_to_index: dict[str, int],
    repo_root: Path,
    expected_count: int = EXPECTED_TEST_COUNT,
) -> list[TestSample]:
    """Load strictly ``split == 'test'`` rows and verify count, uniqueness, and file existence."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    samples: list[TestSample] = []
    seen_hashes: set[str] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (row.get("split") or "").strip() != "test":
                # Never access train or validation rows/paths.
                continue

            raw_path = (row.get("image_path") or "").strip()
            label = (row.get("label") or "").strip()
            sha256 = (row.get("sha256") or "").strip()

            if label not in class_to_index:
                raise ValueError(f"Unknown label {label!r} in test row {raw_path!r}.")
            if sha256 in seen_hashes:
                raise ValueError(f"Duplicate SHA-256 {sha256} in test split: {raw_path!r}.")
            seen_hashes.add(sha256)

            abs_path = Path(raw_path) if Path(raw_path).is_absolute() else (repo_root / raw_path)
            if not abs_path.is_file():
                raise FileNotFoundError(f"Test image missing on disk: {abs_path}")

            samples.append(
                TestSample(
                    image_path=abs_path,
                    relative_path=raw_path,
                    label=label,
                    class_index=class_to_index[label],
                    sha256=sha256,
                )
            )

    if len(samples) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} test images, found {len(samples)}."
        )
    return samples


def write_confusion_matrix_csv(cm: list[list[int]], class_names: list[str], path: Path) -> None:
    """Save labeled confusion matrix (rows=true, cols=predicted) as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *class_names])
        for label, row in zip(class_names, cm):
            writer.writerow([label, *row])


def write_classification_report_csv(
    per_class: list[dict[str, Any]],
    cm: list[list[int]],
    path: Path,
) -> None:
    """Save per-class classification report CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["index", "label", "support", "correct", "incorrect", "precision", "recall", "f1"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in per_class:
            idx = entry["index"]
            correct = cm[idx][idx]
            incorrect = entry["support"] - correct
            writer.writerow(
                {
                    "index": idx,
                    "label": entry["label"],
                    "support": entry["support"],
                    "correct": correct,
                    "incorrect": incorrect,
                    "precision": entry["precision"],
                    "recall": entry["recall"],
                    "f1": entry["f1"],
                }
            )


def run_evaluation(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    manifest_path: Path = DEFAULT_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run formal one-time held-out test evaluation."""
    if checkpoint_path.name != "best_model.pt":
        raise ValueError(f"Expected best_model.pt checkpoint, got {checkpoint_path.name!r}.")

    device = resolve_device("cuda")
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")

    arch = str(ckpt["arch"])
    if arch != "efficientnet_b0":
        raise ValueError(f"Expected efficientnet_b0 checkpoint, got {arch!r}.")

    num_classes = int(ckpt["num_classes"])
    class_to_index: dict[str, int] = dict(ckpt["class_to_index"])
    index_to_class = [label for label, _ in sorted(class_to_index.items(), key=lambda kv: kv[1])]

    image_size = (int(ckpt["image_size"][0]), int(ckpt["image_size"][1]))
    pad_color = (int(ckpt["pad_color"][0]), int(ckpt["pad_color"][1]), int(ckpt["pad_color"][2]))
    mean = tuple(float(v) for v in ckpt["normalization"]["mean"])
    std = tuple(float(v) for v in ckpt["normalization"]["std"])
    dropout = float((ckpt.get("config") or {}).get("dropout", 0.3))

    test_samples = load_test_samples(
        manifest_path=manifest_path,
        class_to_index=class_to_index,
        repo_root=REPO_ROOT,
        expected_count=EXPECTED_TEST_COUNT,
    )

    model = build_efficientnet_b0(num_classes=num_classes, pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    dataset = TestOnlyDataset(
        samples=test_samples,
        image_size=image_size,
        pad_color=pad_color,
        mean=mean,  # type: ignore[arg-type]
        std=std,  # type: ignore[arg-type]
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    ce_criterion = nn.CrossEntropyLoss()
    running_ce_loss = 0.0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    misclassified: list[dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_inference_s = 0.0
    t_eval_start = time.perf_counter()

    with torch.inference_mode():
        for images, targets, rel_paths in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_inf = time.perf_counter()

            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_inference_s += time.perf_counter() - t_inf

            loss = ce_criterion(logits, targets)
            bsz = targets.size(0)
            running_ce_loss += float(loss.item()) * bsz

            t_cpu = targets.cpu().numpy()
            p_cpu = preds.cpu().numpy()
            prob_cpu = probs.cpu().numpy()

            all_targets.append(t_cpu)
            all_preds.append(p_cpu)

            for i in range(bsz):
                if int(t_cpu[i]) != int(p_cpu[i]):
                    misclassified.append(
                        {
                            "image_path": rel_paths[i],
                            "true_label": index_to_class[int(t_cpu[i])],
                            "predicted_label": index_to_class[int(p_cpu[i])],
                            "predicted_confidence": round(float(prob_cpu[i, int(p_cpu[i])]), 6),
                            "true_class_probability": round(float(prob_cpu[i, int(t_cpu[i])]), 6),
                        }
                    )

    total_eval_s = time.perf_counter() - t_eval_start
    peak_vram_mb = format_vram_mb(device)

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    if len(y_true) != EXPECTED_TEST_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_TEST_COUNT} evaluated predictions, got {len(y_true)}.")

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=num_classes,
        class_names=index_to_class,
    )
    incorrect_count = int(np.sum(y_true != y_pred))
    correct_count = int(np.sum(y_true == y_pred))
    test_ce_loss = running_ce_loss / len(y_true)
    avg_inf_ms = (total_inference_s * 1000.0) / len(y_true)
    avg_total_ms = (total_eval_s * 1000.0) / len(y_true)

    results: dict[str, Any] = {
        "checkpoint_path": checkpoint_path.relative_to(REPO_ROOT).as_posix(),
        "manifest_path": manifest_path.relative_to(REPO_ROOT).as_posix(),
        "split_evaluated": "test",
        "arch": arch,
        "checkpoint_best_epoch": ckpt.get("best_epoch"),
        "device": f"{device} ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else str(device),
        "preprocessing": {
            "image_size": list(image_size),
            "pad_color": list(pad_color),
            "mean": list(mean),
            "std": list(std),
            "augmentation": False,
        },
        "total_samples": int(len(y_true)),
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "test_ce_loss": round(test_ce_loss, 6),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "timing": {
            "total_evaluation_time_s": round(total_eval_s, 3),
            "total_model_inference_time_s": round(total_inference_s, 3),
            "avg_inference_time_ms_per_image": round(avg_inf_ms, 4),
            "avg_end_to_end_time_ms_per_image": round(avg_total_ms, 4),
        },
        "peak_gpu_memory_mb": peak_vram_mb,
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "misclassified_samples": misclassified,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(results, output_dir / "test_metrics.json")
    write_confusion_matrix_csv(metrics["confusion_matrix"], index_to_class, output_dir / "confusion_matrix.csv")
    write_classification_report_csv(metrics["per_class"], metrics["confusion_matrix"], output_dir / "classification_report.csv")

    return results


def main() -> int:
    results = run_evaluation()
    print(f"Split evaluated: {results['split_evaluated']} ({results['total_samples']} images)")
    print(f"Checkpoint: {results['checkpoint_path']} (best_epoch={results['checkpoint_best_epoch']})")
    print(f"Device: {results['device']}")
    print(f"Correct: {results['correct_predictions']} | Incorrect: {results['incorrect_predictions']}")
    print(f"Test CE Loss: {results['test_ce_loss']:.6f}")
    print(f"Accuracy: {results['accuracy']:.6f} ({results['accuracy'] * 100:.4f}%)")
    print(
        f"Macro Precision: {results['macro_precision']:.6f} | "
        f"Macro Recall: {results['macro_recall']:.6f} | "
        f"Macro F1: {results['macro_f1']:.6f}"
    )
    print(f"Weighted F1: {results['weighted_f1']:.6f}")
    print(
        f"Timing -> avg model inference: {results['timing']['avg_inference_time_ms_per_image']:.4f} ms/img | "
        f"total evaluation: {results['timing']['total_evaluation_time_s']:.3f} s"
    )
    print(f"Peak GPU memory: {results['peak_gpu_memory_mb']:.2f} MB")
    print("Per-class report:")
    for row in results["per_class"]:
        print(
            f"  {row['index']:2d} | {row['label']:45s} | "
            f"sup={row['support']:3d} P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f}"
        )
    if results["misclassified_samples"]:
        print(f"Misclassified ({len(results['misclassified_samples'])}):")
        for m in results["misclassified_samples"]:
            print(
                f"  {m['true_label']} -> {m['predicted_label']} "
                f"(conf={m['predicted_confidence']:.4f}, true_p={m['true_class_probability']:.4f}) | {m['image_path']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
