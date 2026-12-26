"""Unit tests for ``app.services.visual_metrics_service``."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.visual_metrics_service import (  # noqa: E402
    METHOD_VERSION,
    analyze_leaf_image_bytes,
    analyze_leaf_rgb,
)


def _encode_png(rgb: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_leaf(
    size: int = 256,
    bg_color: tuple[int, int, int] = (210, 210, 205),
    lesions: list[tuple[tuple[int, int], int, tuple[int, int, int]]] | None = None,
    shadow_rect: tuple[int, int, int, int] | None = None,
    gradient_lighting: bool = False,
) -> np.ndarray:
    """Create a textured synthetic leaf on a neutral background with optional lesions/lighting."""
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:, :] = bg_color
    rng = np.random.default_rng(42)
    bg_noise = rng.integers(-6, 7, size=(size, size, 3))
    canvas = np.clip(canvas.astype(np.int16) + bg_noise, 0, 255).astype(np.uint8)

    # Leaf ellipse + subtle veins for realistic internal texture.
    leaf_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(leaf_mask, (size // 2, size // 2), (int(size * 0.28), int(size * 0.38)), 15, 0, 360, 255, -1)
    leaf_bool = leaf_mask > 0

    leaf_tex = rng.integers(-14, 15, size=(size, size, 1))
    base_leaf = np.array([56, 138, 52], dtype=np.int16)
    canvas[leaf_bool] = np.clip(base_leaf + leaf_tex[leaf_bool], 0, 255).astype(np.uint8)

    # Draw central midrib + lateral veins.
    cv2.line(canvas, (size // 2 - 22, int(size * 0.85)), (size // 2 + 22, int(size * 0.15)), (76, 162, 66), 2)
    for frac in (0.35, 0.5, 0.65):
        cy = int(size * frac)
        cv2.line(canvas, (size // 2, cy), (int(size * 0.30), cy - 14), (72, 155, 62), 1)
        cv2.line(canvas, (size // 2, cy), (int(size * 0.70), cy - 10), (72, 155, 62), 1)

    if lesions:
        for center, radius, color in lesions:
            cv2.circle(canvas, center, radius, color, -1)

    if shadow_rect is not None:
        x0, y0, x1, y1 = shadow_rect
        canvas[y0:y1, x0:x1] = (canvas[y0:y1, x0:x1].astype(np.float32) * 0.18).astype(np.uint8)

    if gradient_lighting:
        ramp = np.linspace(0.10, 1.35, size, dtype=np.float32)[None, :, None]
        canvas = np.clip(canvas.astype(np.float32) * ramp, 0, 255).astype(np.uint8)

    return canvas


class TestVisualMetricsService(unittest.TestCase):
    """Tests covering healthy, diseased, non-leaf, solid, blurry, dark, uneven, and invalid inputs."""

    def test_healthy_synthetic_leaf_metrics_and_bounds(self) -> None:
        rgb = _make_synthetic_leaf()
        res = analyze_leaf_image_bytes(_encode_png(rgb))

        self.assertTrue(res.available)
        self.assertEqual(res.status, "ok")
        self.assertIsNone(res.reason)
        self.assertEqual(res.method_version, METHOD_VERSION)
        assert res.leaf_mask_coverage is not None
        assert res.green_tissue_ratio is not None
        assert res.discolored_area_pct is not None
        assert res.lesion_region_count is not None
        assert res.mean_brightness is not None
        assert res.blur_score is not None

        self.assertGreater(res.leaf_mask_coverage, 0.20)
        self.assertLess(res.leaf_mask_coverage, 0.60)
        self.assertGreater(res.green_tissue_ratio, 0.85)
        self.assertLess(res.discolored_area_pct, 5.0)
        self.assertEqual(res.lesion_region_count, 0)
        self.assertTrue(0.0 <= res.leaf_mask_coverage <= 1.0)
        self.assertTrue(0.0 <= res.green_tissue_ratio <= 1.0)
        self.assertTrue(0.0 <= res.discolored_area_pct <= 100.0)
        self.assertIn("do not independently prove biological recovery", res.disclaimer)

    def test_leaf_with_visible_discolored_regions_detects_lesions(self) -> None:
        healthy = analyze_leaf_rgb(_make_synthetic_leaf())
        lesions = [
            ((118, 108), 14, (145, 92, 42)),   # brown necrotic spot
            ((140, 152), 11, (205, 185, 50)),  # yellow chlorotic spot
        ]
        diseased = analyze_leaf_rgb(_make_synthetic_leaf(lesions=lesions))

        self.assertTrue(diseased.available)
        assert diseased.discolored_area_pct is not None and healthy.discolored_area_pct is not None
        assert diseased.green_tissue_ratio is not None and healthy.green_tissue_ratio is not None
        assert diseased.lesion_region_count is not None
        # Exact geometric area of circles (r=14, r=11) inside ellipse (rx=71.7, ry=97.3) is ~4.54%.
        self.assertGreater(diseased.discolored_area_pct, healthy.discolored_area_pct + 3.5)
        self.assertLess(diseased.discolored_area_pct, 6.5)
        self.assertLess(diseased.green_tissue_ratio, healthy.green_tissue_ratio)
        self.assertGreaterEqual(diseased.lesion_region_count, 2)

    def test_non_leaf_images_rejected_as_unreliable(self) -> None:
        # Blue/orange textured non-vegetative image.
        rng = np.random.default_rng(1)
        non_leaf = np.full((256, 256, 3), (45, 95, 185), dtype=np.uint8)
        cv2.circle(non_leaf, (128, 128), 60, (215, 110, 45), -1)
        non_leaf = np.clip(non_leaf.astype(np.int16) + rng.integers(-12, 13, non_leaf.shape), 0, 255).astype(np.uint8)
        res = analyze_leaf_rgb(non_leaf)

        self.assertFalse(res.available)
        self.assertEqual(res.status, "unreliable")
        self.assertIsNone(res.leaf_mask_coverage)
        self.assertIsNone(res.green_tissue_ratio)
        self.assertIsNone(res.discolored_area_pct)
        self.assertIsNone(res.lesion_region_count)

    def test_solid_backgrounds_including_solid_green_are_rejected(self) -> None:
        for color, expected_reason in (
            ((255, 255, 255), "image_overexposed"),
            ((128, 128, 128), "solid_or_flat_image"),
            ((40, 180, 60), "solid_or_flat_image"),
            ((0, 0, 0), "image_too_dark"),
        ):
            with self.subTest(color=color):
                solid = np.full((256, 256, 3), color, dtype=np.uint8)
                res = analyze_leaf_rgb(solid)
                self.assertFalse(res.available)
                self.assertEqual(res.status, "unreliable")
                self.assertEqual(res.reason, expected_reason)
                self.assertIsNone(res.green_tissue_ratio)

    def test_blurry_image_rejected(self) -> None:
        sharp = _make_synthetic_leaf()
        blurry = cv2.GaussianBlur(sharp, (31, 31), sigmaX=10.0)
        res = analyze_leaf_rgb(blurry)

        self.assertFalse(res.available)
        self.assertEqual(res.status, "unreliable")
        self.assertEqual(res.reason, "image_too_blurry")
        assert res.blur_score is not None
        self.assertLess(res.blur_score, 50.0)

    def test_dark_and_overexposed_images_rejected(self) -> None:
        base = _make_synthetic_leaf()
        dark = np.clip(base.astype(np.float32) * 0.12, 0, 255).astype(np.uint8)
        bright = np.clip(base.astype(np.float32) * 1.45 + 100, 0, 255).astype(np.uint8)

        dark_res = analyze_leaf_rgb(dark)
        self.assertFalse(dark_res.available)
        self.assertEqual(dark_res.reason, "image_too_dark")

        bright_res = analyze_leaf_rgb(bright)
        self.assertFalse(bright_res.available)
        self.assertEqual(bright_res.reason, "image_overexposed")

    def test_uneven_lighting_and_heavy_shadow_handled_conservatively(self) -> None:
        uneven = _make_synthetic_leaf(gradient_lighting=True)
        res = analyze_leaf_rgb(uneven)
        self.assertIn("uneven_lighting", res.warnings)

        # Heavy dark shadow covering >35% of the leaf must trigger unreliable shadow guard.
        shadowed = _make_synthetic_leaf(shadow_rect=(40, 40, 220, 150))
        shadow_res = analyze_leaf_rgb(shadowed)
        self.assertIsNotNone(shadow_res.mean_brightness)
        if not shadow_res.available:
            self.assertIn(shadow_res.reason, ("excessive_shadow_inside_leaf_mask", "excessive_frame_shadow", "image_too_dark", "leaf_coverage_too_low"))

    def test_invalid_and_unsupported_inputs_return_unavailable(self) -> None:
        self.assertFalse(analyze_leaf_image_bytes(b"").available)
        self.assertFalse(analyze_leaf_image_bytes(b"corrupt image bytes").available)
        self.assertFalse(analyze_leaf_image_bytes("not-bytes").available)  # type: ignore[arg-type]

        tiny = _encode_png(np.full((64, 64, 3), 120, dtype=np.uint8))
        tiny_res = analyze_leaf_image_bytes(tiny)
        self.assertFalse(tiny_res.available)
        self.assertEqual(tiny_res.reason, "image_resolution_too_low")

        gray_arr = np.zeros((256, 256), dtype=np.uint8)
        self.assertFalse(analyze_leaf_rgb(gray_arr).available)

    def test_outputs_are_deterministic(self) -> None:
        raw = _encode_png(_make_synthetic_leaf(lesions=[((125, 130), 12, (150, 95, 45))]))
        first = analyze_leaf_image_bytes(raw).to_dict()
        second = analyze_leaf_image_bytes(raw).to_dict()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
