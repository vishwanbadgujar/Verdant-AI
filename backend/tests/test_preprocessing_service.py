"""Unit tests for ``app.services.preprocessing_service``."""

from __future__ import annotations

from io import BytesIO
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

# Ensure ``backend`` is importable when running unittest from repo root or backend/.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.preprocessing_service import (  # noqa: E402
    DEFAULT_TARGET_SIZE,
    ImagePreprocessingError,
    decode_image_to_rgb,
    letterbox_resize,
    normalize_image,
    preprocess_image,
    preprocess_image_with_metadata,
)


def _encode_image(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Encode a Pillow image into bytes in the specified format."""
    buffer = BytesIO()
    if fmt.upper() == "JPEG" and image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format=fmt)
    return buffer.getvalue()


class TestValidImages(unittest.TestCase):
    """Tests covering valid RGB image preprocessing across formats and options."""

    def test_rgb_png_defaults_to_pytorch_ready_chw_float32(self) -> None:
        img = Image.new("RGB", (300, 300), color=(64, 128, 255))
        result = preprocess_image(_encode_image(img, "PNG"))

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (3, DEFAULT_TARGET_SIZE[0], DEFAULT_TARGET_SIZE[1]))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(result.flags["C_CONTIGUOUS"])
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)
        # Verify RGB channel ordering is preserved (not swapped to BGR).
        self.assertAlmostEqual(float(result[0, 112, 112]), 64 / 255.0, places=2)
        self.assertAlmostEqual(float(result[1, 112, 112]), 128 / 255.0, places=2)
        self.assertAlmostEqual(float(result[2, 112, 112]), 1.0, places=2)

    def test_rgb_jpeg_and_webp_supported(self) -> None:
        img = Image.new("RGB", (224, 224), color=(20, 180, 90))
        for fmt in ("JPEG", "WEBP"):
            with self.subTest(fmt=fmt):
                result = preprocess_image(_encode_image(img, fmt))
                self.assertEqual(result.shape, (3, 224, 224))
                self.assertEqual(result.dtype, np.float32)
                self.assertGreaterEqual(float(result.min()), 0.0)
                self.assertLessEqual(float(result.max()), 1.0)

    def test_channel_last_option_returns_hwc(self) -> None:
        img = Image.new("RGB", (224, 224), color=(255, 0, 0))
        result = preprocess_image(_encode_image(img, "PNG"), channel_first=False)

        self.assertEqual(result.shape, (224, 224, 3))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(result.flags["C_CONTIGUOUS"])
        self.assertAlmostEqual(float(result[100, 100, 0]), 1.0, places=4)
        self.assertAlmostEqual(float(result[100, 100, 1]), 0.0, places=4)
        self.assertAlmostEqual(float(result[100, 100, 2]), 0.0, places=4)

    def test_configurable_target_size_square_and_rectangular(self) -> None:
        img = Image.new("RGB", (300, 300), color=(100, 150, 200))
        for target_size in ((128, 128), (256, 192)):
            with self.subTest(target_size=target_size):
                result = preprocess_image(_encode_image(img, "PNG"), target_size=target_size)
                self.assertEqual(result.shape, (3, target_size[0], target_size[1]))

    def test_exact_target_size_needs_no_padding(self) -> None:
        img = Image.new("RGB", (224, 224), color=(12, 34, 56))
        meta = preprocess_image_with_metadata(_encode_image(img, "PNG"))

        self.assertEqual(meta.original_size, (224, 224))
        self.assertEqual(meta.resized_size, (224, 224))
        self.assertEqual(meta.padding, (0, 0, 0, 0))
        self.assertAlmostEqual(meta.scale, 1.0, places=6)

    def test_small_image_upscales_with_normalization_bounds(self) -> None:
        img = Image.new("RGB", (64, 32), color=(255, 255, 255))
        meta = preprocess_image_with_metadata(_encode_image(img, "PNG"))

        self.assertEqual(meta.array.shape, (3, 224, 224))
        self.assertEqual(meta.resized_size, (112, 224))
        self.assertEqual(meta.padding, (56, 56, 0, 0))
        self.assertGreaterEqual(float(meta.array.min()), 0.0)
        self.assertLessEqual(float(meta.array.max()), 1.0)


class TestGrayscaleAndModes(unittest.TestCase):
    """Tests covering grayscale, alpha, palette, and 16-bit image modes."""

    def test_grayscale_l_image_converts_to_3_channel_rgb(self) -> None:
        gray = Image.new("L", (256, 256), color=128)
        result = preprocess_image(_encode_image(gray, "PNG"))

        self.assertEqual(result.shape, (3, 224, 224))
        self.assertEqual(result.dtype, np.float32)
        expected = 128 / 255.0
        for c in range(3):
            self.assertAlmostEqual(float(result[c, 112, 112]), expected, places=2)

    def test_grayscale_la_image_composites_alpha_onto_pad_color(self) -> None:
        la = Image.new("LA", (224, 224), color=(200, 0))  # fully transparent
        result = preprocess_image(_encode_image(la, "PNG"), pad_color=(10, 20, 30))

        self.assertEqual(result.shape, (3, 224, 224))
        self.assertAlmostEqual(float(result[0, 112, 112]), 10 / 255.0, places=3)
        self.assertAlmostEqual(float(result[1, 112, 112]), 20 / 255.0, places=3)
        self.assertAlmostEqual(float(result[2, 112, 112]), 30 / 255.0, places=3)

    def test_rgba_transparent_image_composites_onto_pad_color(self) -> None:
        rgba = Image.new("RGBA", (224, 224), color=(255, 0, 0, 0))
        # Paint an opaque green center square.
        for y in range(60, 164):
            for x in range(60, 164):
                rgba.putpixel((x, y), (0, 255, 0, 255))

        result = preprocess_image(_encode_image(rgba, "PNG"), pad_color=(0, 0, 0))
        self.assertEqual(result.shape, (3, 224, 224))
        # Transparent corner becomes black pad color.
        self.assertAlmostEqual(float(result[:, 10, 10].sum()), 0.0, places=5)
        # Opaque center remains green.
        self.assertAlmostEqual(float(result[0, 112, 112]), 0.0, places=5)
        self.assertAlmostEqual(float(result[1, 112, 112]), 1.0, places=5)
        self.assertAlmostEqual(float(result[2, 112, 112]), 0.0, places=5)

    def test_palette_image_converts_to_rgb(self) -> None:
        rgb = Image.new("RGB", (200, 200), color=(40, 160, 80))
        palette = rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=4)
        result = preprocess_image(_encode_image(palette, "PNG"))

        self.assertEqual(result.shape, (3, 224, 224))
        self.assertAlmostEqual(float(result[0, 112, 112]), 40 / 255.0, places=2)
        self.assertAlmostEqual(float(result[1, 112, 112]), 160 / 255.0, places=2)
        self.assertAlmostEqual(float(result[2, 112, 112]), 80 / 255.0, places=2)

    def test_16bit_grayscale_scales_instead_of_clipping(self) -> None:
        arr16 = np.full((224, 224), 32768, dtype=np.uint16)  # ~50% brightness
        img16 = Image.fromarray(arr16)
        result = preprocess_image(_encode_image(img16, "PNG"))

        self.assertEqual(result.shape, (3, 224, 224))
        self.assertAlmostEqual(float(result[0, 112, 112]), 0.5, delta=0.02)


class TestAspectRatioPreservation(unittest.TestCase):
    """Tests ensuring resizing preserves aspect ratio with centered padding."""

    def test_landscape_image_adds_vertical_padding(self) -> None:
        # 448 x 224 (2:1 aspect ratio) -> resized to 112 x 224, padded 56 top & 56 bottom.
        img = Image.new("RGB", (448, 224), color=(50, 200, 50))
        meta = preprocess_image_with_metadata(_encode_image(img, "PNG"), pad_color=(0, 0, 0))

        self.assertEqual(meta.original_size, (224, 448))
        self.assertEqual(meta.resized_size, (112, 224))
        self.assertEqual(meta.padding, (56, 56, 0, 0))
        self.assertAlmostEqual(meta.scale, 0.5, places=6)

        arr = meta.array
        # Top and bottom padding bands must be pure black.
        self.assertEqual(float(arr[:, :56, :].max()), 0.0)
        self.assertEqual(float(arr[:, 168:, :].max()), 0.0)
        # Center image content must stay green.
        self.assertAlmostEqual(float(arr[1, 112, 112]), 200 / 255.0, places=2)

    def test_portrait_image_adds_horizontal_padding(self) -> None:
        # 224 x 448 (1:2 aspect ratio) -> resized to 224 x 112, padded 56 left & 56 right.
        img = Image.new("RGB", (224, 448), color=(50, 200, 50))
        meta = preprocess_image_with_metadata(_encode_image(img, "PNG"), pad_color=(0, 0, 0))

        self.assertEqual(meta.original_size, (448, 224))
        self.assertEqual(meta.resized_size, (224, 112))
        self.assertEqual(meta.padding, (0, 0, 56, 56))
        self.assertAlmostEqual(meta.scale, 0.5, places=6)

        arr = meta.array
        # Left and right padding bands must be pure black.
        self.assertEqual(float(arr[:, :, :56].max()), 0.0)
        self.assertEqual(float(arr[:, :, 168:].max()), 0.0)
        # Center image content must stay green.
        self.assertAlmostEqual(float(arr[1, 112, 112]), 200 / 255.0, places=2)

    def test_odd_aspect_ratio_preserves_ratio_and_exact_canvas_size(self) -> None:
        orig_w, orig_h = 301, 150
        img = Image.new("RGB", (orig_w, orig_h), color=(180, 90, 45))
        meta = preprocess_image_with_metadata(_encode_image(img, "PNG"), target_size=(224, 224))

        new_h, new_w = meta.resized_size
        top, bottom, left, right = meta.padding
        self.assertEqual(meta.array.shape, (3, 224, 224))
        self.assertEqual(new_h + top + bottom, 224)
        self.assertEqual(new_w + left + right, 224)
        # Padding must be centered (at most 1px difference for odd totals).
        self.assertLessEqual(abs(top - bottom), 1)
        self.assertLessEqual(abs(left - right), 1)

        orig_ratio = orig_w / orig_h
        resized_ratio = new_w / new_h
        self.assertAlmostEqual(resized_ratio, orig_ratio, delta=0.02)

    def test_circle_is_not_stretched_in_wide_image(self) -> None:
        # Draw a circle of radius 60 centered in a 400 x 200 canvas.
        canvas = np.zeros((200, 400, 3), dtype=np.uint8)
        cv2.circle(canvas, (200, 100), 60, (0, 255, 0), thickness=-1)
        image_bytes = _encode_image(Image.fromarray(canvas, mode="RGB"), "PNG")

        result = preprocess_image(image_bytes, target_size=(224, 224), channel_first=False)
        green_mask = result[:, :, 1] > 0.5
        ys, xs = np.where(green_mask)
        bbox_h = int(ys.max() - ys.min() + 1)
        bbox_w = int(xs.max() - xs.min() + 1)

        # If stretched, bbox_w/bbox_h would be ~0.5; preserved ratio keeps it ~1.0.
        self.assertAlmostEqual(bbox_w / bbox_h, 1.0, delta=0.05)


class TestInvalidInputsAndErrors(unittest.TestCase):
    """Tests ensuring invalid images and bad parameters fail gracefully."""

    def test_empty_bytes_raises_preprocessing_error(self) -> None:
        with self.assertRaises(ImagePreprocessingError):
            preprocess_image(b"")

    def test_non_bytes_input_raises_preprocessing_error(self) -> None:
        with self.assertRaises(ImagePreprocessingError):
            preprocess_image("not-bytes")  # type: ignore[arg-type]

    def test_random_corrupt_bytes_raises_preprocessing_error(self) -> None:
        with self.assertRaises(ImagePreprocessingError):
            preprocess_image(b"this is definitely not an image file")

    def test_truncated_png_raises_preprocessing_error(self) -> None:
        img = Image.new("RGB", (200, 200), color=(10, 20, 30))
        valid_bytes = _encode_image(img, "PNG")
        truncated = valid_bytes[: len(valid_bytes) // 3]
        with self.assertRaises(ImagePreprocessingError):
            preprocess_image(truncated)

    def test_invalid_target_size_raises_preprocessing_error(self) -> None:
        img = Image.new("RGB", (200, 200), color=(10, 20, 30))
        data = _encode_image(img, "PNG")
        for bad_size in ((0, 224), (-224, 224), (224,), (224.0, 224), (True, 224)):
            with self.subTest(bad_size=bad_size):
                with self.assertRaises(ImagePreprocessingError):
                    preprocess_image(data, target_size=bad_size)  # type: ignore[arg-type]

    def test_invalid_pad_color_raises_preprocessing_error(self) -> None:
        img = Image.new("RGB", (200, 200), color=(10, 20, 30))
        data = _encode_image(img, "PNG")
        for bad_color in ((-1, 0, 0), (0, 256, 0), (0, 0), (0, False, 0)):
            with self.subTest(bad_color=bad_color):
                with self.assertRaises(ImagePreprocessingError):
                    preprocess_image(data, pad_color=bad_color)  # type: ignore[arg-type]

    def test_letterbox_rejects_non_3_channel_array(self) -> None:
        gray = np.zeros((100, 100), dtype=np.uint8)
        with self.assertRaises(ImagePreprocessingError):
            letterbox_resize(gray)

    def test_normalize_rejects_empty_array(self) -> None:
        with self.assertRaises(ImagePreprocessingError):
            normalize_image(np.array([], dtype=np.uint8))

    def test_opencv_error_is_wrapped_in_preprocessing_error(self) -> None:
        rgb = np.zeros((100, 200, 3), dtype=np.uint8)
        with patch("app.services.preprocessing_service.cv2.resize", side_effect=cv2.error("boom")):
            with self.assertRaises(ImagePreprocessingError):
                letterbox_resize(rgb, target_size=(224, 224))

    def test_decode_handles_decompression_bomb(self) -> None:
        img = Image.new("RGB", (10, 10), color=(0, 0, 0))
        data = _encode_image(img, "PNG")
        with patch(
            "app.services.preprocessing_service.Image.open",
            side_effect=Image.DecompressionBombError("too big"),
        ):
            with self.assertRaises(ImagePreprocessingError):
                decode_image_to_rgb(data)


if __name__ == "__main__":
    unittest.main()
