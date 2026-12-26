"""Standalone dataset auditing and preparation script for VERDANT AI (MVP-15).

Audits the 15 selected PlantVillage classes (10 Tomato, 3 Potato, 2 Bell Pepper)
without moving, deleting, renaming, or modifying any original images:
  1. Verifies file readability and supported image formats (JPEG, PNG, WebP).
  2. Reports corrupted, unreadable, or unsupported files.
  3. Calculates per-class and total image counts.
  4. Detects exact duplicate images globally via SHA-256 content hashes.
  5. Produces a reproducible stratified 70/15/15 train/val/test split (seed=42)
     at the SHA-256 group level so duplicate images never cross splits.
  6. Exports a CSV manifest plus Markdown and JSON audit reports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from typing import Any, Final, Sequence

from PIL import Image, UnidentifiedImageError

DEFAULT_SEED: Final[int] = 42
DEFAULT_TRAIN_RATIO: Final[float] = 0.70
DEFAULT_VAL_RATIO: Final[float] = 0.15
DEFAULT_TEST_RATIO: Final[float] = 0.15
EXCLUDED_DUPLICATE_SPLIT: Final[str] = "excluded_duplicate"

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
SUPPORTED_PIL_FORMATS: Final[frozenset[str]] = frozenset({"JPEG", "PNG", "WEBP"})

# Exact PlantVillage folder names for the 15 MVP classes.
SELECTED_CLASSES: Final[tuple[str, ...]] = (
    # Bell Pepper (2)
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    # Potato (3)
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    # Tomato (10)
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
)

SPLITS: Final[tuple[str, ...]] = ("train", "val", "test")

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR: Final[Path] = REPO_ROOT / "backend" / "data" / "raw" / "plantvillage" / "raw" / "color"
DEFAULT_OUTPUT_DIR: Final[Path] = REPO_ROOT / "backend" / "data" / "processed"


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """Metadata for a single valid image included in the manifest."""

    image_path: str
    label: str
    crop: str
    format: str
    width: int
    height: int
    file_size_bytes: int
    sha256: str
    is_duplicate: bool = False
    duplicate_group_size: int = 1
    split: str = ""


@dataclass(frozen=True, slots=True)
class IssueRecord:
    """Metadata for a corrupted, unreadable, or unsupported file."""

    path: str
    label: str
    issue_type: str  # "corrupted" or "unsupported_format"
    reason: str


@dataclass(frozen=True, slots=True)
class DuplicateGroup:
    """Exact duplicate image group sharing an identical SHA-256 hash."""

    sha256: str
    count: int
    classes: tuple[str, ...]
    paths: tuple[str, ...]
    is_cross_class: bool


def _extract_crop_name(label: str) -> str:
    """Extract a clean crop name from a PlantVillage class folder label."""
    prefix = label.split("___", 1)[0]
    return prefix.replace(",_", " ").replace("_", " ").strip()


def _format_path(path: Path, base_dir: Path | None) -> str:
    """Return a portable POSIX path relative to ``base_dir`` when possible."""
    resolved = path.resolve()
    if base_dir is not None:
        try:
            return resolved.relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            pass
    return resolved.as_posix()


def validate_split_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> tuple[float, float, float]:
    """Validate that train/val/test split ratios are positive and sum to 1.0."""
    ratios = (float(train_ratio), float(val_ratio), float(test_ratio))
    if any(r <= 0.0 for r in ratios):
        raise ValueError(f"All split ratios must be positive, got {ratios}.")
    total = sum(ratios)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f} ({ratios}).")
    return ratios


def compute_sha256(raw_bytes: bytes) -> str:
    """Compute the lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def inspect_image_file(
    path: Path,
    label: str,
    relative_to: Path | None = REPO_ROOT,
) -> tuple[ImageRecord | None, IssueRecord | None]:
    """Read, validate format/readability, and hash a single candidate image file.

    Does not modify the file on disk.
    """
    display_path = _format_path(path, relative_to)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        return None, IssueRecord(
            path=display_path,
            label=label,
            issue_type="unsupported_format",
            reason=f"Unsupported file extension: {ext or '<none>'}",
        )

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return None, IssueRecord(
            path=display_path,
            label=label,
            issue_type="corrupted",
            reason=f"Unreadable file: {exc}",
        )

    if not raw_bytes:
        return None, IssueRecord(
            path=display_path,
            label=label,
            issue_type="corrupted",
            reason="Empty file (0 bytes)",
        )

    sha256 = compute_sha256(raw_bytes)

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in SUPPORTED_PIL_FORMATS:
                return None, IssueRecord(
                    path=display_path,
                    label=label,
                    issue_type="unsupported_format",
                    reason=f"Unsupported decoded image format: {img_format or '<unknown>'}",
                )
            width, height = img.size
            if width <= 0 or height <= 0:
                return None, IssueRecord(
                    path=display_path,
                    label=label,
                    issue_type="corrupted",
                    reason=f"Invalid image dimensions: {width}x{height}",
                )
            # Force full pixel decoding so truncated or damaged streams fail here.
            img.load()
    except Image.DecompressionBombError as exc:
        return None, IssueRecord(
            path=display_path,
            label=label,
            issue_type="corrupted",
            reason=f"Decompression bomb safety limit exceeded: {exc}",
        )
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return None, IssueRecord(
            path=display_path,
            label=label,
            issue_type="corrupted",
            reason=f"Corrupted or unreadable image: {exc}",
        )

    return (
        ImageRecord(
            image_path=display_path,
            label=label,
            crop=_extract_crop_name(label),
            format=img_format,
            width=int(width),
            height=int(height),
            file_size_bytes=len(raw_bytes),
            sha256=sha256,
        ),
        None,
    )


def scan_dataset(
    dataset_dir: Path,
    selected_classes: Sequence[str] = SELECTED_CLASSES,
    relative_to: Path | None = REPO_ROOT,
) -> tuple[list[ImageRecord], list[IssueRecord], list[DuplicateGroup], list[str]]:
    """Scan all selected class directories and detect corrupt files and exact duplicates.

    Returns:
        Tuple of ``(valid_records, issues, duplicate_groups, ignored_classes)``.
    """
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    available_dirs = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir())
    selected_set = set(selected_classes)
    missing = [cls for cls in selected_classes if cls not in available_dirs]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} selected class director{'y' if len(missing) == 1 else 'ies'} "
            f"in {dataset_dir}: {missing}"
        )
    ignored_classes = [name for name in available_dirs if name not in selected_set]

    raw_records: list[ImageRecord] = []
    issues: list[IssueRecord] = []

    for label in sorted(selected_classes):
        class_dir = dataset_dir / label
        files = sorted(p for p in class_dir.rglob("*") if p.is_file())
        for file_path in files:
            record, issue = inspect_image_file(file_path, label=label, relative_to=relative_to)
            if record is not None:
                raw_records.append(record)
            if issue is not None:
                issues.append(issue)

    # Group valid images globally by SHA-256 hash.
    hash_to_records: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in raw_records:
        hash_to_records[rec.sha256].append(rec)

    duplicate_groups: list[DuplicateGroup] = []
    annotated_records: list[ImageRecord] = []

    for digest in sorted(hash_to_records):
        group = sorted(hash_to_records[digest], key=lambda r: (r.label, r.image_path))
        group_size = len(group)
        is_dup = group_size > 1
        if is_dup:
            classes = tuple(sorted({r.label for r in group}))
            duplicate_groups.append(
                DuplicateGroup(
                    sha256=digest,
                    count=group_size,
                    classes=classes,
                    paths=tuple(r.image_path for r in group),
                    is_cross_class=len(classes) > 1,
                )
            )
        for rec in group:
            annotated_records.append(
                ImageRecord(
                    image_path=rec.image_path,
                    label=rec.label,
                    crop=rec.crop,
                    format=rec.format,
                    width=rec.width,
                    height=rec.height,
                    file_size_bytes=rec.file_size_bytes,
                    sha256=rec.sha256,
                    is_duplicate=is_dup,
                    duplicate_group_size=group_size,
                )
            )

    annotated_records.sort(key=lambda r: (r.label, r.image_path))
    duplicate_groups.sort(key=lambda g: (-g.count, g.sha256))
    return annotated_records, issues, duplicate_groups, ignored_classes


def _compute_split_targets(total: int, ratios: tuple[float, float, float]) -> dict[str, int]:
    """Allocate integer split targets using largest-remainder rounding."""
    exact = [total * r for r in ratios]
    floors = [int(x) for x in exact]
    remainder = total - sum(floors)
    order = sorted(range(len(SPLITS)), key=lambda i: (-(exact[i] - floors[i]), i))
    for i in range(remainder):
        floors[order[i]] += 1
    return dict(zip(SPLITS, floors))


def _primary_label_for_group(group: Sequence[ImageRecord]) -> str:
    """Select a deterministic primary stratification label for a SHA-256 group."""
    counts = Counter(r.label for r in group)
    # Majority label; tie-break alphabetically for determinism.
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def deduplicate_records(
    records: Sequence[ImageRecord],
) -> tuple[list[ImageRecord], list[ImageRecord], list[dict[str, str]]]:
    """Keep exactly one deterministic representative per SHA-256 hash.

    For each exact duplicate group:
      - Majority label wins (alphabetical tie-break for rare cross-class groups).
      - Among records with that label, the lexicographically first ``image_path``
        is retained as the model-ready representative.
      - All remaining copies are excluded from train/val/test splits and labeled
        with ``split="excluded_duplicate"``.

    Returns:
        Tuple of ``(representative_records, excluded_records, exclusion_log)``.
    """
    groups_by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        groups_by_hash[rec.sha256].append(rec)

    representatives: list[ImageRecord] = []
    excluded: list[ImageRecord] = []
    exclusion_log: list[dict[str, str]] = []

    for digest in sorted(groups_by_hash):
        group = groups_by_hash[digest]
        primary_label = _primary_label_for_group(group)
        ordered = sorted(
            group,
            key=lambda r: (0 if r.label == primary_label else 1, r.label, r.image_path),
        )
        rep = ordered[0]
        representatives.append(rep)
        for dup in ordered[1:]:
            excluded.append(replace(dup, split=EXCLUDED_DUPLICATE_SPLIT))
            exclusion_log.append(
                {
                    "sha256": digest,
                    "retained_path": rep.image_path,
                    "retained_label": rep.label,
                    "excluded_path": dup.image_path,
                    "excluded_label": dup.label,
                }
            )

    representatives.sort(key=lambda r: (r.label, r.image_path))
    excluded.sort(key=lambda r: (r.label, r.image_path))
    exclusion_log.sort(key=lambda row: (row["excluded_label"], row["excluded_path"]))
    return representatives, excluded, exclusion_log


def stratified_split_unique(
    records: Sequence[ImageRecord],
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> list[ImageRecord]:
    """Assign reproducible stratified 70/15/15 splits over deduplicated unique images.

    Raises ``RuntimeError`` if any SHA-256 hash appears more than once in ``records``.
    """
    ratios = validate_split_ratios(train_ratio, val_ratio, test_ratio)
    seen_hashes: set[str] = set()
    for rec in records:
        if rec.sha256 in seen_hashes:
            raise RuntimeError(
                f"Duplicate SHA-256 {rec.sha256} passed to stratified_split_unique: {rec.image_path}"
            )
        seen_hashes.add(rec.sha256)

    rng = random.Random(seed)
    by_label: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_label[rec.label].append(rec)

    split_records: list[ImageRecord] = []
    for label in sorted(by_label):
        # Sort before shuffling so results are invariant to input order.
        cls_records = sorted(by_label[label], key=lambda r: (r.sha256, r.image_path))
        rng.shuffle(cls_records)

        targets = _compute_split_targets(len(cls_records), ratios)
        idx = 0
        for split_name in SPLITS:
            count = targets[split_name]
            for rec in cls_records[idx : idx + count]:
                split_records.append(replace(rec, split=split_name))
            idx += count

    split_records.sort(key=lambda r: (r.split, r.label, r.image_path))
    verify_model_ready_integrity(split_records)
    return split_records


def stratified_group_split(
    records: Sequence[ImageRecord],
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> tuple[list[ImageRecord], list[ImageRecord], list[dict[str, str]]]:
    """Deduplicate exact SHA-256 copies and split unique representatives 70/15/15.

    Only one representative per exact SHA-256 duplicate group enters train, val,
    or test. Additional duplicate copies are excluded with ``split="excluded_duplicate"``.

    Returns:
        Tuple of ``(model_ready_records, excluded_duplicate_records, exclusion_log)``.
    """
    representatives, excluded, exclusion_log = deduplicate_records(records)
    model_ready_records = stratified_split_unique(
        representatives,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    return model_ready_records, excluded, exclusion_log


def verify_model_ready_integrity(records: Sequence[ImageRecord]) -> None:
    """Assert that every SHA-256 hash appears exactly once across train/val/test."""
    hash_counts: Counter[str] = Counter()
    hash_splits: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        if rec.split not in SPLITS:
            raise RuntimeError(f"Invalid model-ready split {rec.split!r} assigned to {rec.image_path}")
        hash_counts[rec.sha256] += 1
        hash_splits[rec.sha256].add(rec.split)

    repeated = {digest: count for digest, count in hash_counts.items() if count > 1}
    if repeated:
        sample = list(repeated.items())[:5]
        raise RuntimeError(
            f"Duplicate SHA-256 hashes found in model-ready splits ({len(repeated)} hashes): {sample}"
        )

    leaked = {digest: sorted(s) for digest, s in hash_splits.items() if len(s) > 1}
    if leaked:
        sample = list(leaked.items())[:5]
        raise RuntimeError(f"Duplicate leakage detected across splits for {len(leaked)} hashes: {sample}")


def verify_no_duplicate_leakage(records: Sequence[ImageRecord]) -> None:
    """Backward-compatible wrapper verifying uniqueness and zero split leakage."""
    verify_model_ready_integrity(records)


def build_audit_summary(
    all_valid_records: Sequence[ImageRecord],
    model_ready_records: Sequence[ImageRecord],
    excluded_records: Sequence[ImageRecord],
    exclusion_log: Sequence[dict[str, str]],
    issues: Sequence[IssueRecord],
    duplicate_groups: Sequence[DuplicateGroup],
    selected_classes: Sequence[str],
    ignored_classes: Sequence[str],
    dataset_dir: Path,
    seed: int,
    ratios: tuple[float, float, float],
) -> dict[str, Any]:
    """Build a structured JSON-serializable audit summary dictionary."""
    sorted_classes = sorted(selected_classes)
    class_to_idx = {label: idx for idx, label in enumerate(sorted_classes)}

    format_counts = dict(sorted(Counter(r.format for r in all_valid_records).items()))
    split_totals = {s: sum(1 for r in model_ready_records if r.split == s) for s in SPLITS}
    corrupted_issues = [i for i in issues if i.issue_type == "corrupted"]
    unsupported_issues = [i for i in issues if i.issue_type == "unsupported_format"]

    per_class: list[dict[str, Any]] = []
    for label in sorted_classes:
        raw_cls_recs = [r for r in all_valid_records if r.label == label]
        mr_cls_recs = [r for r in model_ready_records if r.label == label]
        excl_cls_count = sum(1 for r in excluded_records if r.label == label)
        cls_splits = {s: sum(1 for r in mr_cls_recs if r.split == s) for s in SPLITS}
        cls_corrupted = sum(1 for i in corrupted_issues if i.label == label)
        cls_unsupported = sum(1 for i in unsupported_issues if i.label == label)
        cls_dup_files = sum(1 for r in raw_cls_recs if r.is_duplicate)
        raw_total = len(raw_cls_recs)
        mr_total = len(mr_cls_recs)
        per_class.append(
            {
                "index": class_to_idx[label],
                "label": label,
                "crop": _extract_crop_name(label),
                "total_valid": raw_total,
                "duplicate_files": cls_dup_files,
                "excluded_duplicates": excl_cls_count,
                "model_ready_total": mr_total,
                "train": cls_splits["train"],
                "val": cls_splits["val"],
                "test": cls_splits["test"],
                "train_pct": round(100.0 * cls_splits["train"] / mr_total, 2) if mr_total else 0.0,
                "val_pct": round(100.0 * cls_splits["val"] / mr_total, 2) if mr_total else 0.0,
                "test_pct": round(100.0 * cls_splits["test"] / mr_total, 2) if mr_total else 0.0,
                "corrupted": cls_corrupted,
                "unsupported_format": cls_unsupported,
            }
        )

    crop_totals = dict(sorted(Counter(r.crop for r in all_valid_records).items()))
    model_ready_crop_totals = dict(sorted(Counter(r.crop for r in model_ready_records).items()))
    unique_hashes = len({r.sha256 for r in all_valid_records})
    duplicate_files_extra = len(all_valid_records) - unique_hashes
    duplicate_files_involved = sum(g.count for g in duplicate_groups)
    cross_class_dups = [g for g in duplicate_groups if g.is_cross_class]
    model_ready_unique_hashes = len({r.sha256 for r in model_ready_records})

    return {
        "dataset_dir": _format_path(dataset_dir, REPO_ROOT),
        "seed": seed,
        "split_ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "selected_class_count": len(sorted_classes),
        "ignored_class_count": len(ignored_classes),
        "ignored_classes": list(ignored_classes),
        "class_to_index": class_to_idx,
        "totals": {
            "files_scanned": len(all_valid_records) + len(issues),
            "valid_images": len(all_valid_records),
            "unique_sha256_hashes": unique_hashes,
            "corrupted_images": len(corrupted_issues),
            "unsupported_format_files": len(unsupported_issues),
            "duplicate_groups": len(duplicate_groups),
            "duplicate_files_involved": duplicate_files_involved,
            "duplicate_files_extra": duplicate_files_extra,
            "excluded_duplicate_copies": len(excluded_records),
            "cross_class_duplicate_groups": len(cross_class_dups),
            "model_ready_images": len(model_ready_records),
            "model_ready_unique_sha256_hashes": model_ready_unique_hashes,
            "train": split_totals["train"],
            "val": split_totals["val"],
            "test": split_totals["test"],
        },
        "format_counts": format_counts,
        "crop_totals": crop_totals,
        "model_ready_crop_totals": model_ready_crop_totals,
        "per_class": per_class,
        "duplicate_groups": [asdict(g) for g in duplicate_groups],
        "excluded_duplicates": list(exclusion_log),
        "issues": [asdict(i) for i in issues],
        "leakage_check_passed": True,
        "unique_hash_integrity_passed": model_ready_unique_hashes == len(model_ready_records),
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a clean, human-readable Markdown audit report."""
    t = summary["totals"]
    ratios = summary["split_ratios"]
    mr_total = max(t["model_ready_images"], 1)

    lines: list[str] = [
        "# VERDANT AI — PlantVillage MVP-15 Dataset Audit Report",
        "",
        f"- **Dataset path:** `{summary['dataset_dir']}`",
        f"- **Selected classes:** {summary['selected_class_count']} (ignored {summary['ignored_class_count']} non-MVP classes)",
        f"- **Random seed:** `{summary['seed']}`",
        f"- **Target split ratios:** train `{ratios['train']:.0%}` / val `{ratios['val']:.0%}` / test `{ratios['test']:.0%}`",
        f"- **Cross-split duplicate leakage check:** {'PASSED (0 shared SHA-256 hashes)' if summary['leakage_check_passed'] else 'FAILED'}",
        f"- **Model-ready SHA-256 uniqueness check:** {'PASSED (every hash appears exactly once)' if summary['unique_hash_integrity_passed'] else 'FAILED'}",
        "",
        "## Original Audit Totals (Raw Dataset Unmodified)",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Files scanned (MVP classes) | {t['files_scanned']:,} |",
        f"| Valid readable images | {t['valid_images']:,} |",
        f"| Unique SHA-256 hashes | {t['unique_sha256_hashes']:,} |",
        f"| Corrupted / unreadable images | {t['corrupted_images']:,} |",
        f"| Unsupported format files | {t['unsupported_format_files']:,} |",
        f"| Exact duplicate groups | {t['duplicate_groups']:,} |",
        f"| Duplicate files involved | {t['duplicate_files_involved']:,} |",
        f"| Extra duplicate copies | {t['duplicate_files_extra']:,} |",
        f"| Cross-class duplicate groups | {t['cross_class_duplicate_groups']:,} |",
        "",
        "## Model-Ready Deduplicated Split Totals",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Excluded duplicate copies | {t['excluded_duplicate_copies']:,} |",
        f"| Model-ready images (unique SHA-256) | {t['model_ready_images']:,} |",
        f"| Train split | {t['train']:,} ({100.0 * t['train'] / mr_total:.2f}%) |",
        f"| Validation split | {t['val']:,} ({100.0 * t['val'] / mr_total:.2f}%) |",
        f"| Test split | {t['test']:,} ({100.0 * t['test'] / mr_total:.2f}%) |",
        "",
        "## Format Distribution (Original Valid Images)",
        "",
        "| Format | Count |",
        "| --- | ---: |",
    ]
    for fmt, count in summary["format_counts"].items():
        lines.append(f"| {fmt} | {count:,} |")

    lines.extend([
        "",
        "## Crop Totals",
        "",
        "| Crop | Original Valid | Model-Ready Unique |",
        "| --- | ---: | ---: |",
    ])
    for crop, count in summary["crop_totals"].items():
        mr_crop = summary["model_ready_crop_totals"].get(crop, 0)
        lines.append(f"| {crop} | {count:,} | {mr_crop:,} |")

    lines.extend([
        "",
        "## Class Distribution & Model-Ready Split Breakdown",
        "",
        "| # | Class | Raw Valid | Dup Files | Excluded Dups | Model-Ready | Train | Val | Test | Corrupted | Unsupported |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in summary["per_class"]:
        lines.append(
            f"| {row['index']} | `{row['label']}` | {row['total_valid']:,} | "
            f"{row['duplicate_files']:,} | {row['excluded_duplicates']:,} | "
            f"{row['model_ready_total']:,} | "
            f"{row['train']:,} ({row['train_pct']:.1f}%) | "
            f"{row['val']:,} ({row['val_pct']:.1f}%) | "
            f"{row['test']:,} ({row['test_pct']:.1f}%) | "
            f"{row['corrupted']:,} | {row['unsupported_format']:,} |"
        )

    lines.extend(["", "## Corrupted & Unsupported Files", ""])
    if summary["issues"]:
        lines.extend([
            "| Type | Class | Path | Reason |",
            "| --- | --- | --- | --- |",
        ])
        for issue in summary["issues"]:
            lines.append(
                f"| {issue['issue_type']} | `{issue['label']}` | `{issue['path']}` | {issue['reason']} |"
            )
    else:
        lines.append("None detected.")

    lines.extend(["", "## Exact Duplicate Groups (SHA-256)", ""])
    dup_groups = summary["duplicate_groups"]
    if dup_groups:
        cross_count = summary["totals"]["cross_class_duplicate_groups"]
        lines.append(
            f"Detected **{len(dup_groups)}** exact duplicate groups (**{cross_count}** cross-class). "
            f"One representative per group is retained for model-ready splits; "
            f"**{t['excluded_duplicate_copies']}** additional copies are excluded."
        )
        lines.append("")
        shown = dup_groups[:50]
        lines.extend([
            "| SHA-256 (prefix) | Count | Cross-Class | Classes | Paths |",
            "| --- | ---: | --- | --- | --- |",
        ])
        for g in shown:
            classes_str = ", ".join(f"`{c}`" for c in g["classes"])
            paths_str = "<br>".join(f"`{p}`" for p in g["paths"])
            lines.append(
                f"| `{g['sha256'][:12]}` | {g['count']} | {'Yes' if g['is_cross_class'] else 'No'} | "
                f"{classes_str} | {paths_str} |"
            )
        if len(dup_groups) > len(shown):
            lines.append(
                f"\n*Showing first {len(shown)} of {len(dup_groups)} groups. "
                "See `audit_report.json` for the complete list.*"
            )
    else:
        lines.append("No exact duplicate images detected.")

    lines.extend(["", "## Excluded Duplicate Copies", ""])
    excl_list = summary["excluded_duplicates"]
    if excl_list:
        lines.extend([
            "| SHA-256 (prefix) | Excluded Copy | Retained Representative |",
            "| --- | --- | --- |",
        ])
        for item in excl_list:
            lines.append(
                f"| `{item['sha256'][:12]}` | `{item['excluded_path']}` | `{item['retained_path']}` |"
            )
    else:
        lines.append("No duplicate copies excluded.")

    lines.append("")
    return "\n".join(lines)


def write_outputs(
    full_audit_records: Sequence[ImageRecord],
    model_ready_records: Sequence[ImageRecord],
    summary: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Write full audit manifest, deduplicated model-ready manifest, and audit reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_manifest_csv = output_dir / "mvp_15_manifest.csv"
    model_ready_csv = output_dir / "mvp_15_model_ready_manifest.csv"
    report_json = output_dir / "audit_report.json"
    report_md = output_dir / "audit_report.md"

    fieldnames = [
        "image_path",
        "label",
        "crop",
        "split",
        "format",
        "width",
        "height",
        "file_size_bytes",
        "sha256",
        "is_duplicate",
        "duplicate_group_size",
    ]
    with audit_manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in full_audit_records:
            writer.writerow(asdict(rec))

    with model_ready_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in model_ready_records:
            writer.writerow(asdict(rec))

    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_md.write_text(render_markdown_report(summary), encoding="utf-8")

    return {
        "manifest_csv": audit_manifest_csv,
        "model_ready_manifest_csv": model_ready_csv,
        "report_json": report_json,
        "report_md": report_md,
    }


def run_audit(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    selected_classes: Sequence[str] = SELECTED_CLASSES,
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    relative_to: Path | None = REPO_ROOT,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Run full audit, duplicate exclusion, stratified unique split, and report generation."""
    ratios = validate_split_ratios(train_ratio, val_ratio, test_ratio)
    records, issues, duplicate_groups, ignored_classes = scan_dataset(
        dataset_dir=dataset_dir,
        selected_classes=selected_classes,
        relative_to=relative_to,
    )
    model_ready_records, excluded_records, exclusion_log = stratified_group_split(
        records=records,
        seed=seed,
        train_ratio=ratios[0],
        val_ratio=ratios[1],
        test_ratio=ratios[2],
    )
    full_audit_records = sorted(
        [*model_ready_records, *excluded_records],
        key=lambda r: (r.split, r.label, r.image_path),
    )
    summary = build_audit_summary(
        all_valid_records=full_audit_records,
        model_ready_records=model_ready_records,
        excluded_records=excluded_records,
        exclusion_log=exclusion_log,
        issues=issues,
        duplicate_groups=duplicate_groups,
        selected_classes=selected_classes,
        ignored_classes=ignored_classes,
        dataset_dir=dataset_dir,
        seed=seed,
        ratios=ratios,
    )
    outputs = write_outputs(
        full_audit_records=full_audit_records,
        model_ready_records=model_ready_records,
        summary=summary,
        output_dir=output_dir,
    )
    return summary, outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Audit PlantVillage MVP-15 classes and generate deduplicated model-ready splits."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to PlantVillage color image directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where manifests and audit reports will be saved.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    summary, outputs = run_audit(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    t = summary["totals"]
    print(f"Selected classes: {summary['selected_class_count']}")
    print(f"Files scanned: {t['files_scanned']}")
    print(f"Valid images (raw audit): {t['valid_images']}")
    print(f"Corrupted images: {t['corrupted_images']}")
    print(f"Unsupported format files: {t['unsupported_format_files']}")
    print(
        f"Exact duplicate groups: {t['duplicate_groups']} "
        f"(involved: {t['duplicate_files_involved']}, extra copies excluded: {t['excluded_duplicate_copies']}, "
        f"cross-class groups: {t['cross_class_duplicate_groups']})"
    )
    print(f"Model-ready unique images: {t['model_ready_images']}")
    print(f"Model-ready splits -> train: {t['train']}, val: {t['val']}, test: {t['test']}")
    print("Outputs:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
