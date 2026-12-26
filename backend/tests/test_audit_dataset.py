"""Unit tests for ``backend/scripts/audit_dataset.py``."""

from __future__ import annotations

import csv
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "backend" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_dataset as ad  # noqa: E402


def _make_image_bytes(seed: int, fmt: str = "JPEG", size: tuple[int, int] = (32, 32)) -> bytes:
    """Create deterministic unique image bytes from an integer seed."""
    r = (seed * 37) % 256
    g = (seed * 73 + 50) % 256
    b = (seed * 109 + 100) % 256
    img = Image.new("RGB", size, color=(r, g, b))
    # Vary one pixel to guarantee unique hashes across seeds.
    img.putpixel((seed % size[0], (seed // size[0]) % size[1]), ((r + 17) % 256, g, b))
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _create_mvp_fixture(
    root: Path,
    counts: dict[str, int] | None = None,
    include_non_mvp: bool = True,
) -> dict[str, int]:
    """Create a synthetic PlantVillage-like directory with all 15 MVP classes."""
    dataset_dir = root / "color"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    seed_counter = 1
    actual_counts: dict[str, int] = {}

    for cls in ad.SELECTED_CLASSES:
        cls_dir = dataset_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        n = counts.get(cls, 10) if counts else 10
        actual_counts[cls] = n
        for i in range(n):
            fmt = "JPEG" if i % 3 == 0 else "PNG" if i % 3 == 1 else "WEBP"
            ext = ".JPG" if fmt == "JPEG" else ".png" if fmt == "PNG" else ".webp"
            (cls_dir / f"img_{i:03d}{ext}").write_bytes(_make_image_bytes(seed_counter, fmt=fmt))
            seed_counter += 1

    if include_non_mvp:
        apple_dir = dataset_dir / "Apple___healthy"
        apple_dir.mkdir(parents=True, exist_ok=True)
        (apple_dir / "ignored.jpg").write_bytes(_make_image_bytes(99999, fmt="JPEG"))

    return actual_counts


class TestDatasetAudit(unittest.TestCase):
    """Tests covering filtering, validation, deduplication, splitting, and outputs."""

    def test_selected_classes_count_and_composition(self) -> None:
        self.assertEqual(len(ad.SELECTED_CLASSES), 15)
        self.assertEqual(sum(1 for c in ad.SELECTED_CLASSES if c.startswith("Tomato___")), 10)
        self.assertEqual(sum(1 for c in ad.SELECTED_CLASSES if c.startswith("Potato___")), 3)
        self.assertEqual(sum(1 for c in ad.SELECTED_CLASSES if c.startswith("Pepper,_bell___")), 2)

    def test_filters_only_15_classes_and_counts_accurately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            expected_counts = _create_mvp_fixture(tmp_path)
            dataset_dir = tmp_path / "color"
            output_dir = tmp_path / "out"

            summary, outputs = ad.run_audit(
                dataset_dir=dataset_dir,
                output_dir=output_dir,
                seed=42,
                relative_to=tmp_path,
            )

            self.assertEqual(summary["selected_class_count"], 15)
            self.assertEqual(summary["ignored_class_count"], 1)
            self.assertEqual(summary["ignored_classes"], ["Apple___healthy"])
            self.assertEqual(summary["totals"]["valid_images"], sum(expected_counts.values()))
            self.assertEqual(summary["totals"]["corrupted_images"], 0)
            self.assertEqual(summary["totals"]["unsupported_format_files"], 0)
            self.assertEqual(summary["totals"]["duplicate_groups"], 0)
            for row in summary["per_class"]:
                self.assertEqual(row["total_valid"], expected_counts[row["label"]])
            self.assertTrue(outputs["manifest_csv"].is_file())
            self.assertTrue(outputs["model_ready_manifest_csv"].is_file())
            self.assertTrue(outputs["report_json"].is_file())
            self.assertTrue(outputs["report_md"].is_file())
            self.assertEqual(summary["totals"]["excluded_duplicate_copies"], 0)
            self.assertEqual(summary["totals"]["model_ready_images"], sum(expected_counts.values()))
            self.assertTrue(summary["unique_hash_integrity_passed"])

    def test_detects_corrupted_truncated_empty_and_unsupported_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _create_mvp_fixture(tmp_path, counts={c: 6 for c in ad.SELECTED_CLASSES})
            cls_dir = tmp_path / "color" / "Tomato___healthy"

            # Empty file
            (cls_dir / "empty.jpg").write_bytes(b"")
            # Random corrupt bytes with JPEG extension
            (cls_dir / "corrupt.jpg").write_bytes(b"not a valid jpeg stream")
            # Truncated PNG
            valid_png = _make_image_bytes(50000, fmt="PNG", size=(64, 64))
            (cls_dir / "truncated.png").write_bytes(valid_png[: len(valid_png) // 3])
            # Wrong extension for valid GIF bytes
            gif_buf = BytesIO()
            Image.new("RGB", (16, 16), color=(0, 255, 0)).save(gif_buf, format="GIF")
            (cls_dir / "mislabeled.png").write_bytes(gif_buf.getvalue())
            # Unsupported extension
            (cls_dir / "notes.txt").write_text("metadata", encoding="utf-8")

            summary, outputs = ad.run_audit(
                dataset_dir=tmp_path / "color",
                output_dir=tmp_path / "out",
                relative_to=tmp_path,
            )

            self.assertEqual(summary["totals"]["valid_images"], 15 * 6)
            self.assertEqual(summary["totals"]["corrupted_images"], 3)
            self.assertEqual(summary["totals"]["unsupported_format_files"], 2)

            with outputs["manifest_csv"].open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            manifest_paths = {r["image_path"] for r in rows}
            for bad_name in ("empty.jpg", "corrupt.jpg", "truncated.png", "mislabeled.png", "notes.txt"):
                self.assertFalse(any(p.endswith(bad_name) for p in manifest_paths))

    def test_excludes_extra_duplicates_and_ensures_unique_model_ready_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _create_mvp_fixture(tmp_path, counts={c: 12 for c in ad.SELECTED_CLASSES})
            dataset_dir = tmp_path / "color"

            # Within-class exact duplicate (3 identical copies -> keep 1, exclude 2).
            dup_within = _make_image_bytes(77777, fmt="PNG")
            tomato_dir = dataset_dir / "Tomato___Early_blight"
            for idx in range(3):
                (tomato_dir / f"dup_within_{idx}.png").write_bytes(dup_within)

            # Cross-class exact duplicate (2 identical copies -> keep 1, exclude 1).
            dup_cross = _make_image_bytes(88888, fmt="JPEG")
            (dataset_dir / "Potato___healthy" / "dup_cross_a.jpg").write_bytes(dup_cross)
            (dataset_dir / "Tomato___healthy" / "dup_cross_b.jpg").write_bytes(dup_cross)

            summary, outputs = ad.run_audit(
                dataset_dir=dataset_dir,
                output_dir=tmp_path / "out",
                seed=42,
                relative_to=tmp_path,
            )

            # Original raw audit counts remain intact.
            raw_valid = 15 * 12 + 5
            self.assertEqual(summary["totals"]["valid_images"], raw_valid)
            self.assertEqual(summary["totals"]["unique_sha256_hashes"], raw_valid - 3)
            self.assertEqual(summary["totals"]["duplicate_groups"], 2)
            self.assertEqual(summary["totals"]["duplicate_files_involved"], 5)
            self.assertEqual(summary["totals"]["duplicate_files_extra"], 3)
            self.assertEqual(summary["totals"]["excluded_duplicate_copies"], 3)
            self.assertEqual(summary["totals"]["cross_class_duplicate_groups"], 1)
            self.assertEqual(summary["totals"]["model_ready_images"], raw_valid - 3)
            self.assertTrue(summary["unique_hash_integrity_passed"])
            self.assertTrue(summary["leakage_check_passed"])

            # Check full audit manifest marks excluded copies cleanly.
            with outputs["manifest_csv"].open(encoding="utf-8") as handle:
                full_rows = list(csv.DictReader(handle))
            self.assertEqual(len(full_rows), raw_valid)
            excluded_rows = [r for r in full_rows if r["split"] == ad.EXCLUDED_DUPLICATE_SPLIT]
            active_rows = [r for r in full_rows if r["split"] in ad.SPLITS]
            self.assertEqual(len(excluded_rows), 3)
            self.assertEqual(len(active_rows), raw_valid - 3)

            # Check model-ready manifest contains strictly one copy per SHA-256.
            with outputs["model_ready_manifest_csv"].open(encoding="utf-8") as handle:
                mr_rows = list(csv.DictReader(handle))
            self.assertEqual(len(mr_rows), raw_valid - 3)
            mr_hashes = [r["sha256"] for r in mr_rows]
            self.assertEqual(len(mr_hashes), len(set(mr_hashes)))
            self.assertTrue(all(r["split"] in ad.SPLITS for r in mr_rows))

            # Verify both duplicate hashes appear exactly once in model-ready splits.
            within_hash = ad.compute_sha256(dup_within)
            cross_hash = ad.compute_sha256(dup_cross)
            self.assertEqual(mr_hashes.count(within_hash), 1)
            self.assertEqual(mr_hashes.count(cross_hash), 1)

            # Verify deterministic representative selection kept the lexicographically first copy.
            kept_within = [r["image_path"] for r in mr_rows if r["sha256"] == within_hash][0]
            self.assertTrue(kept_within.endswith("dup_within_0.png"))
            kept_cross = [r["image_path"] for r in mr_rows if r["sha256"] == cross_hash][0]
            self.assertTrue(kept_cross.endswith("dup_cross_a.jpg"))

            # Verify split sums match model-ready total (never include excluded copies).
            t = summary["totals"]
            self.assertEqual(t["train"] + t["val"] + t["test"], t["model_ready_images"])

            # Verify Markdown report surfaces excluded duplicates section clearly.
            report_md = outputs["report_md"].read_text(encoding="utf-8")
            self.assertIn("Excluded Duplicate Copies", report_md)
            self.assertIn("Model-Ready Deduplicated Split Totals", report_md)

    def test_integrity_verifier_rejects_duplicate_hashes_or_bad_split(self) -> None:
        rec_a = ad.ImageRecord("a.jpg", "Tomato___healthy", "Tomato", "JPEG", 32, 32, 100, "abc", True, 2, "train")
        rec_b = ad.ImageRecord("b.jpg", "Tomato___healthy", "Tomato", "JPEG", 32, 32, 100, "abc", True, 2, "train")
        with self.assertRaises(RuntimeError):
            ad.verify_model_ready_integrity([rec_a, rec_b])
        with self.assertRaises(RuntimeError):
            ad.stratified_split_unique([rec_a, rec_b], seed=42)

        bad_split = ad.ImageRecord(
            "c.jpg", "Tomato___healthy", "Tomato", "JPEG", 32, 32, 100, "def", False, 1, ad.EXCLUDED_DUPLICATE_SPLIT
        )
        with self.assertRaises(RuntimeError):
            ad.verify_model_ready_integrity([bad_split])

    def test_split_is_reproducible_with_fixed_seed_and_preserves_originals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _create_mvp_fixture(tmp_path, counts={c: 20 for c in ad.SELECTED_CLASSES})
            dataset_dir = tmp_path / "color"

            before_snapshot = sorted(
                (p.relative_to(dataset_dir).as_posix(), ad.compute_sha256(p.read_bytes()))
                for p in dataset_dir.rglob("*")
                if p.is_file()
            )

            summary_a, out_a = ad.run_audit(
                dataset_dir=dataset_dir,
                output_dir=tmp_path / "out_a",
                seed=42,
                relative_to=tmp_path,
            )
            summary_b, out_b = ad.run_audit(
                dataset_dir=dataset_dir,
                output_dir=tmp_path / "out_b",
                seed=42,
                relative_to=tmp_path,
            )

            self.assertEqual(
                out_a["manifest_csv"].read_text(encoding="utf-8"),
                out_b["manifest_csv"].read_text(encoding="utf-8"),
            )
            self.assertEqual(
                out_a["model_ready_manifest_csv"].read_text(encoding="utf-8"),
                out_b["model_ready_manifest_csv"].read_text(encoding="utf-8"),
            )
            self.assertEqual(summary_a["totals"], summary_b["totals"])
            # 20 images per class -> exact 14 train / 3 val / 3 test.
            for row in summary_a["per_class"]:
                self.assertEqual((row["train"], row["val"], row["test"]), (14, 3, 3))

            after_snapshot = sorted(
                (p.relative_to(dataset_dir).as_posix(), ad.compute_sha256(p.read_bytes()))
                for p in dataset_dir.rglob("*")
                if p.is_file()
            )
            self.assertEqual(before_snapshot, after_snapshot)

            report_data = json.loads(out_a["report_json"].read_text(encoding="utf-8"))
            self.assertEqual(report_data["seed"], 42)
            self.assertTrue(report_data["leakage_check_passed"])
            self.assertTrue(report_data["unique_hash_integrity_passed"])
            self.assertIn("Model-Ready Split Breakdown", out_a["report_md"].read_text(encoding="utf-8"))

    def test_missing_class_and_invalid_ratios_raise_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_ds = tmp_path / "empty_ds"
            empty_ds.mkdir()
            with self.assertRaises(FileNotFoundError):
                ad.run_audit(dataset_dir=empty_ds, output_dir=tmp_path / "out")

        with self.assertRaises(ValueError):
            ad.validate_split_ratios(0.7, 0.2, 0.2)
        with self.assertRaises(ValueError):
            ad.validate_split_ratios(0.8, 0.2, 0.0)


if __name__ == "__main__":
    unittest.main()
