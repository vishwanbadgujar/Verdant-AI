"""Offline unit tests for LocalImageStorageService."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.image_storage_service import (  # noqa: E402
    MAX_IMAGE_PIXELS,
    ImageMimeMismatchError,
    ImageStorageError,
    ImageValidationError,
    LocalImageStorageService,
)


def _img_bytes(fmt: str = "PNG", size: tuple[int, int] = (200, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=(50, 140, 70)).save(buf, format=fmt)
    return buf.getvalue()


class TestLocalImageStorageService(unittest.TestCase):
    def test_save_read_delete_roundtrip_and_format_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = LocalImageStorageService(root_dir=Path(tmp) / "uploads")
            for fmt, expected_ext, expected_mime in (
                ("JPEG", ".jpg", "image/jpeg"),
                ("PNG", ".png", "image/png"),
                ("WEBP", ".webp", "image/webp"),
            ):
                info = svc.save_image(_img_bytes(fmt), declared_content_type=expected_mime)
                self.assertTrue(info.rel_path.endswith(expected_ext))
                self.assertEqual(info.mime_type, expected_mime)
                self.assertEqual(info.width, 200)
                self.assertEqual(info.height, 180)
                self.assertEqual(len(info.sha256), 64)
                self.assertTrue(svc.exists(info.rel_path))
                self.assertEqual(len(svc.read_image(info.rel_path)), info.size_bytes)
                self.assertTrue(svc.delete_image(info.rel_path))
                self.assertFalse(svc.exists(info.rel_path))

    def test_validation_rejects_bad_mime_empty_corrupt_oversize_and_bmp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = LocalImageStorageService(root_dir=Path(tmp) / "uploads")
            with self.assertRaises(ImageValidationError):
                svc.save_image(b"", declared_content_type="image/png")
            with self.assertRaises(ImageValidationError):
                svc.save_image(_img_bytes("PNG"), declared_content_type="image/gif")
            with self.assertRaises(ImageValidationError):
                svc.save_image(b"not valid image", declared_content_type="image/png")
            with self.assertRaises(ImageValidationError):
                svc.save_image(_img_bytes("BMP"))
            with self.assertRaises(ImageValidationError):
                svc.save_image(b"x" * (10 * 1024 * 1024 + 1), declared_content_type="image/png")

    def test_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = LocalImageStorageService(root_dir=Path(tmp) / "uploads")
            for bad in ("../secret.png", "2026/../../etc/passwd", "/abs/path.png", "a\x00b.png", ""):
                with self.assertRaises(ImageStorageError):
                    svc.read_image(bad)
                self.assertFalse(svc.delete_image(bad))

    def test_interrupted_atomic_write_leaves_no_partial_or_temp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "uploads"
            svc = LocalImageStorageService(root_dir=root)
            with patch("app.services.image_storage_service.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(ImageStorageError):
                    svc.save_image(_img_bytes("PNG"), declared_content_type="image/png")
            leftovers = [p for p in root.rglob("*") if p.is_file()]
            self.assertEqual(leftovers, [])

    def test_cleanup_orphaned_images_respects_references_and_grace_period(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "uploads"
            svc = LocalImageStorageService(root_dir=root)
            kept = svc.save_image(_img_bytes("PNG"))
            orphan = svc.save_image(_img_bytes("JPEG"))
            tmp_file = root / ".tmp-abandoned"
            tmp_file.write_bytes(b"partial")

            # Grace period prevents removing fresh files.
            self.assertEqual(svc.cleanup_orphaned_images({kept.rel_path}, grace_seconds=3600.0), 0)
            self.assertTrue(svc.exists(orphan.rel_path))
            self.assertTrue(tmp_file.exists())

            # With grace=0, removes orphan and temp file while keeping referenced image.
            removed = svc.cleanup_orphaned_images({kept.rel_path}, grace_seconds=0.0)
            self.assertEqual(removed, 2)
            self.assertTrue(svc.exists(kept.rel_path))
            self.assertFalse(svc.exists(orphan.rel_path))
            self.assertFalse(tmp_file.exists())

    def test_mime_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = LocalImageStorageService(root_dir=Path(tmp) / "uploads")
            with self.assertRaises(ImageMimeMismatchError):
                svc.save_image(_img_bytes("PNG"), declared_content_type="image/jpeg")
            with self.assertRaises(ImageMimeMismatchError):
                svc.save_image(_img_bytes("JPEG"), declared_content_type="image/webp")

    def test_pixel_limit_concurrent_without_global_mutation_and_decompression_bomb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = LocalImageStorageService(root_dir=Path(tmp) / "uploads")
            original_limit = Image.MAX_IMAGE_PIXELS
            valid_png = _img_bytes("PNG", size=(160, 160))

            def _validate(_):
                return svc.validate_and_inspect(valid_png, declared_content_type="image/png")

            with ThreadPoolExecutor(max_workers=6) as ex:
                results = list(ex.map(_validate, range(12)))
            self.assertEqual(len(results), 12)
            # Process-global Pillow setting must never be mutated.
            self.assertEqual(Image.MAX_IMAGE_PIXELS, original_limit)

            # Explicit pixel-count limit enforcement (without creating a huge image in memory).
            with patch("app.services.image_storage_service.MAX_IMAGE_PIXELS", 100):
                with self.assertRaises(ImageValidationError) as ctx:
                    svc.validate_and_inspect(valid_png, declared_content_type="image/png")
                self.assertIn("safe processing limits", str(ctx.exception))
            self.assertLess(100, MAX_IMAGE_PIXELS)

            # Pillow DecompressionBombError converted cleanly to ImageValidationError.
            with patch("app.services.image_storage_service.Image.open", side_effect=Image.DecompressionBombError("bomb")):
                with self.assertRaises(ImageValidationError) as bomb_ctx:
                    svc.validate_and_inspect(valid_png, declared_content_type="image/png")
                self.assertIn("safe processing limits", str(bomb_ctx.exception))

    def test_symlink_escape_rejected_if_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "uploads"
            outside = Path(tmp) / "secret.png"
            outside.write_bytes(_img_bytes("PNG"))
            svc = LocalImageStorageService(root_dir=root)
            link_path = root / "escape.png"
            try:
                link_path.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Platform/account does not allow creating symlinks.")
            with self.assertRaises(ImageStorageError):
                svc.read_image("escape.png")
            self.assertFalse(svc.delete_image("escape.png"))
            self.assertTrue(outside.exists())


if __name__ == "__main__":
    unittest.main()
