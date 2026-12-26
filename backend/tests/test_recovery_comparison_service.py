"""Offline unit tests for the Phase 3A visual progression comparison engine.

All tests use synthetic ``VisualMetricsResult`` objects and metadata—no raw
PlantVillage images, held-out test data, model weights, CUDA, or network access.
"""

from __future__ import annotations

from dataclasses import replace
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

from app.services.recovery_comparison_service import (  # noqa: E402
    ALLOWED_STATUSES,
    COMPARISON_METHOD_VERSION,
    ComparisonConfig,
    ObservationMetadata,
    assess_leaf_view_continuity,
    compare_visual_observations,
)
from app.services.visual_metrics_service import METHOD_VERSION, VisualMetricsResult  # noqa: E402


def _synthetic_leaf_png(
    axes: tuple[int, int] = (70, 55),
    *,
    angle: float = 0.0,
    brightness_scale: float = 1.0,
    offset: tuple[int, int] = (0, 0),
    size: int = 240,
) -> bytes:
    """Create a deterministic textured synthetic leaf PNG for continuity testing."""
    rng = np.random.default_rng(42)
    img = np.full((size, size, 3), 220, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2 + offset[0], size // 2 + offset[1])
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    # Add natural-like texture/venation so conservative segmentation accepts the leaf.
    noise = rng.integers(-22, 23, size=(size, size), dtype=np.int16)
    g = np.clip(145 + noise, 60, 230).astype(np.uint8)
    r = np.clip(55 + noise // 2, 20, 140).astype(np.uint8)
    b = np.clip(60 + noise // 2, 20, 140).astype(np.uint8)
    leaf_rgb = np.stack([r, g, b], axis=-1)
    # Add simple central vein.
    cv2.line(
        leaf_rgb,
        (center[0] - axes[0] + 8, center[1]),
        (center[0] + axes[0] - 8, center[1]),
        (95, 185, 90),
        3,
    )
    img[mask > 0] = leaf_rgb[mask > 0]
    if brightness_scale != 1.0:
        img = np.clip(img.astype(np.float32) * brightness_scale, 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _metrics(**overrides) -> VisualMetricsResult:
    base = VisualMetricsResult(
        available=True,
        status="ok",
        reason=None,
        warnings=(),
        leaf_mask_coverage=0.45,
        green_tissue_ratio=0.80,
        discolored_area_pct=15.0,
        lesion_region_count=8,
        mean_brightness=125.0,
        blur_score=800.0,
        shadow_ratio_in_mask=0.05,
        unclassified_ratio_in_mask=0.05,
        method_version=METHOD_VERSION,
    )
    return replace(base, **overrides)


def _eligible_meta(**overrides) -> ObservationMetadata:
    base = ObservationMetadata(
        prediction_status="above_threshold",
        diagnosis_available=True,
        predicted_class="Tomato___Early_blight",
        crop="Tomato",
        ood_available=True,
        ood_status="in_distribution",
        is_ood=False,
        is_uncertain=False,
        leaf_continuity="user_confirmed_same_leaf",
    )
    return replace(base, **overrides)


class TestRecoveryComparisonEngine(unittest.TestCase):
    """Covers all required progression, comparability, structural, and safety cases."""

    def test_baseline_only(self) -> None:
        m = _metrics()
        res = compare_visual_observations(m, None, baseline_meta=_eligible_meta())
        self.assertEqual(res.status, "baseline_only")
        self.assertIsNotNone(res.baseline_metrics)
        self.assertIsNone(res.followup_metrics)
        self.assertIsNone(res.deltas)
        self.assertFalse(res.comparability["comparable"])
        self.assertEqual(res.method_version, COMPARISON_METHOD_VERSION)
        self.assertIn("do not prove", res.disclaimer.lower())

    def test_clear_visual_improvement(self) -> None:
        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80, lesion_region_count=8)
        f = _metrics(discolored_area_pct=9.0, green_tissue_ratio=0.88, lesion_region_count=4)
        res = compare_visual_observations(
            b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
        )
        self.assertEqual(res.status, "visual_improvement_observed")
        self.assertTrue(res.comparability["comparable"])
        self.assertFalse(res.continuity["identity_proven"])
        self.assertIn("leaf_continuity_not_proven_by_cv", res.warnings)
        self.assertEqual(res.deltas["discolored_area_pct"], -6.0)
        self.assertEqual(res.deltas["green_tissue_ratio"], 0.08)
        self.assertEqual(res.deltas["lesion_region_count"], -4)
        # Ensure status wording never uses cured / recovered / biologically recovered.
        self.assertNotIn("cured", res.status)
        self.assertNotIn("recovered", res.status)

    def test_clear_visual_deterioration(self) -> None:
        b = _metrics(discolored_area_pct=8.0, green_tissue_ratio=0.90, lesion_region_count=5)
        f = _metrics(discolored_area_pct=16.5, green_tissue_ratio=0.79, lesion_region_count=3)
        res = compare_visual_observations(
            b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
        )
        self.assertEqual(res.status, "visual_deterioration_observed")
        self.assertTrue(res.comparability["comparable"])
        self.assertEqual(res.deltas["discolored_area_pct"], 8.5)
        self.assertEqual(res.deltas["green_tissue_ratio"], -0.11)
        # Coalescing lesions reduce count while discoloration worsens -> explicit note.
        self.assertIn("lesion_count_decreased_while_discoloration_increased", res.warnings)

    def test_contradictory_metrics_return_inconclusive(self) -> None:
        # Discolored% dropped strongly, but green ratio ALSO dropped -> contradiction.
        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80)
        f = _metrics(discolored_area_pct=8.0, green_tissue_ratio=0.75)
        res = compare_visual_observations(
            b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
        )
        self.assertEqual(res.status, "inconclusive")
        self.assertIn("contradictory_visual_metrics", res.warnings)

    def test_single_metric_and_deadband_return_inconclusive(self) -> None:
        b = _metrics(discolored_area_pct=10.0, green_tissue_ratio=0.85)
        # Within deadbands (|d_disc| < 2.0, |d_green| < 0.03).
        f_small = _metrics(discolored_area_pct=8.5, green_tissue_ratio=0.87)
        res_small = compare_visual_observations(
            b, f_small, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
        )
        self.assertEqual(res_small.status, "inconclusive")
        self.assertIn("change_within_provisional_deadband", res_small.warnings)

        # Only discolored_area_pct exceeds deadband; green_tissue_ratio stays inside deadband.
        f_one = _metrics(discolored_area_pct=6.0, green_tissue_ratio=0.86)
        res_one = compare_visual_observations(
            b, f_one, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()
        )
        self.assertEqual(res_one.status, "inconclusive")
        self.assertIn("insufficient_dual_metric_agreement", res_one.warnings)

    def test_brightness_blur_and_framing_mismatches(self) -> None:
        b = _metrics(mean_brightness=120.0, blur_score=500.0, leaf_mask_coverage=0.45)

        r_bright = compare_visual_observations(b, _metrics(mean_brightness=180.0, discolored_area_pct=5.0, green_tissue_ratio=0.92))
        self.assertEqual(r_bright.status, "inconclusive")
        self.assertFalse(r_bright.comparability["checks"]["brightness_comparable"])
        self.assertIn("brightness_mismatch", r_bright.warnings)

        r_blur_ratio = compare_visual_observations(b, _metrics(blur_score=2000.0, discolored_area_pct=5.0, green_tissue_ratio=0.92))
        self.assertEqual(r_blur_ratio.status, "inconclusive")
        self.assertFalse(r_blur_ratio.comparability["checks"]["blur_comparable"])
        self.assertIn("blur_mismatch", r_blur_ratio.warnings)

        r_blur_min = compare_visual_observations(b, _metrics(blur_score=30.0, discolored_area_pct=5.0, green_tissue_ratio=0.92))
        self.assertEqual(r_blur_min.status, "inconclusive")
        self.assertIn("blur_below_minimum", r_blur_min.warnings)

        r_frame = compare_visual_observations(b, _metrics(leaf_mask_coverage=0.80, discolored_area_pct=5.0, green_tissue_ratio=0.92))
        self.assertEqual(r_frame.status, "inconclusive")
        self.assertFalse(r_frame.comparability["checks"]["coverage_comparable"])
        self.assertIn("framing_coverage_mismatch", r_frame.warnings)

    def test_uneven_lighting_and_shadow_warnings(self) -> None:
        b = _metrics()
        r_uneven = compare_visual_observations(
            b, _metrics(warnings=("uneven_lighting",), discolored_area_pct=5.0, green_tissue_ratio=0.92)
        )
        self.assertEqual(r_uneven.status, "inconclusive")
        self.assertIn("uneven_lighting_warning", r_uneven.warnings)

        r_shadow_warn = compare_visual_observations(
            b, _metrics(warnings=("moderate_shadow_detected",), discolored_area_pct=5.0, green_tissue_ratio=0.92)
        )
        self.assertEqual(r_shadow_warn.status, "inconclusive")
        self.assertIn("shadow_warning", r_shadow_warn.warnings)

        r_shadow_ratio = compare_visual_observations(
            b, _metrics(shadow_ratio_in_mask=0.22, discolored_area_pct=5.0, green_tissue_ratio=0.92)
        )
        self.assertEqual(r_shadow_ratio.status, "inconclusive")
        self.assertIn("shadow_warning", r_shadow_ratio.warnings)

    def test_different_method_versions_and_missing_metrics(self) -> None:
        b = _metrics(method_version="opencv_hsv_lab_v1")
        f_ver = _metrics(method_version="opencv_hsv_lab_v2", discolored_area_pct=5.0, green_tissue_ratio=0.92)
        r_ver = compare_visual_observations(b, f_ver)
        self.assertEqual(r_ver.status, "inconclusive")
        self.assertIn("method_version_mismatch", r_ver.warnings)
        self.assertIsNone(r_ver.deltas)

        f_unavail = VisualMetricsResult(available=False, status="unavailable", reason="image_too_blurry")
        r_unavail = compare_visual_observations(b, f_unavail)
        self.assertEqual(r_unavail.status, "inconclusive")
        self.assertIn("followup_metrics_unavailable", r_unavail.warnings)

        f_nan = _metrics(discolored_area_pct=float("nan"))
        r_nan = compare_visual_observations(b, f_nan)
        self.assertEqual(r_nan.status, "inconclusive")
        self.assertIn("followup_invalid_discolored_area_pct", r_nan.warnings)

    def test_crop_mismatch_and_unsupported_crop(self) -> None:
        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80)
        f = _metrics(discolored_area_pct=5.0, green_tissue_ratio=0.92)
        r_mismatch = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(crop="Tomato"),
            followup_meta=_eligible_meta(crop="Potato", predicted_class="Potato___Early_blight"),
        )
        self.assertEqual(r_mismatch.status, "inconclusive")
        self.assertFalse(r_mismatch.comparability["checks"]["same_supported_crop"])
        self.assertIn("crop_mismatch", r_mismatch.warnings)

        r_unsupp = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(crop="Grape"),
            followup_meta=_eligible_meta(crop="Grape"),
        )
        self.assertEqual(r_unsupp.status, "inconclusive")
        self.assertIn("baseline_unsupported_crop", r_unsupp.warnings)

    def test_structural_diseases_return_inconclusive_with_warning(self) -> None:
        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80)
        f = _metrics(discolored_area_pct=5.0, green_tissue_ratio=0.92)
        for cls_name in (
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
            "Tomato___Tomato_mosaic_virus",
        ):
            res = compare_visual_observations(
                b,
                f,
                baseline_meta=_eligible_meta(predicted_class=cls_name),
                followup_meta=_eligible_meta(predicted_class=cls_name),
            )
            self.assertEqual(res.status, "inconclusive")
            self.assertFalse(res.comparability["checks"]["no_structural_disease_limit"])
            self.assertIn("baseline_structural_disease_color_limitation", res.warnings)
            self.assertIn("automated_color_progression_not_supported_for_structural_viral_disease", res.warnings)
            # Deltas still recorded descriptively for future history display.
            self.assertEqual(res.deltas["discolored_area_pct"], -10.0)

    def test_ood_uncertain_and_ood_unavailable_safety_gates(self) -> None:
        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80)
        f = _metrics(discolored_area_pct=5.0, green_tissue_ratio=0.92)

        # OOD -> not_eligible (both baseline and followup).
        r_ood_f = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(),
            followup_meta=_eligible_meta(
                prediction_status="out_of_distribution",
                diagnosis_available=False,
                ood_status="out_of_distribution",
                is_ood=True,
            ),
        )
        self.assertEqual(r_ood_f.status, "not_eligible")
        self.assertIn("followup_out_of_distribution", r_ood_f.warnings)
        self.assertIsNone(r_ood_f.deltas)

        r_ood_b = compare_visual_observations(
            b, None, baseline_meta=_eligible_meta(is_ood=True, ood_status="out_of_distribution")
        )
        self.assertEqual(r_ood_b.status, "not_eligible")
        self.assertIn("baseline_out_of_distribution", r_ood_b.warnings)

        # Uncertain -> inconclusive (never improvement/deterioration).
        r_unc = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(),
            followup_meta=_eligible_meta(prediction_status="uncertain", is_uncertain=True),
        )
        self.assertEqual(r_unc.status, "inconclusive")
        self.assertIn("followup_prediction_uncertain", r_unc.warnings)

        # OOD unavailable -> inconclusive even when prediction_status is above_threshold.
        r_no_ood = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(),
            followup_meta=_eligible_meta(ood_available=False, ood_status="unavailable", is_ood=None),
        )
        self.assertEqual(r_no_ood.status, "inconclusive")
        self.assertIn("followup_ood_screening_unavailable", r_no_ood.warnings)

    def test_determinism_config_validation_and_allowed_statuses(self) -> None:
        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80)
        f = _metrics(discolored_area_pct=8.0, green_tissue_ratio=0.89)
        r1 = compare_visual_observations(b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()).to_dict()
        r2 = compare_visual_observations(b, f, baseline_meta=_eligible_meta(), followup_meta=_eligible_meta()).to_dict()
        self.assertEqual(r1, r2)
        self.assertIn(r1["status"], ALLOWED_STATUSES)
        self.assertEqual(r1["comparability"]["threshold_type"], "provisional_engineering_threshold")

        # Invalid custom config values rejected cleanly.
        with self.assertRaises(ValueError):
            ComparisonConfig(discolored_deadband_pp=0.0)
        with self.assertRaises(ValueError):
            ComparisonConfig(max_blur_ratio=1.0)
        with self.assertRaises(ValueError):
            ComparisonConfig(green_ratio_deadband=1.5)
        with self.assertRaises(ValueError):
            ComparisonConfig(max_continuity_aspect_ratio_diff=1.0)
        with self.assertRaises(ValueError):
            ComparisonConfig(max_continuity_solidity_diff=1.5)
        with self.assertRaises(ValueError):
            ComparisonConfig(max_continuity_hu_distance=0.0)

    def test_different_leaves_same_crop_unverified_and_shape_mismatch(self) -> None:
        b = _metrics(discolored_area_pct=18.0, green_tissue_ratio=0.76, lesion_region_count=9)
        f = _metrics(discolored_area_pct=6.0, green_tissue_ratio=0.91, lesion_region_count=2)

        # Unverified continuity (omitted/default None) fails closed even with improving metrics.
        res_unverified = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(leaf_continuity=None),
            followup_meta=_eligible_meta(leaf_continuity=None),
        )
        self.assertEqual(res_unverified.status, "inconclusive")
        self.assertFalse(res_unverified.comparability["checks"]["leaf_continuity_confirmed"])
        self.assertIn("leaf_continuity_unverified", res_unverified.warnings)
        self.assertFalse(res_unverified.continuity["identity_proven"])

        # Explicit different leaf reported by user.
        res_diff_reported = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(),
            followup_meta=_eligible_meta(leaf_continuity="different_leaf_or_view"),
        )
        self.assertEqual(res_diff_reported.status, "inconclusive")
        self.assertIn("different_leaf_or_view_reported", res_diff_reported.warnings)

        # Two clearly different tomato leaf silhouettes (round vs elongated narrow leaf).
        round_leaf = _synthetic_leaf_png(axes=(65, 62))
        narrow_leaf = _synthetic_leaf_png(axes=(95, 32))
        check = assess_leaf_view_continuity(round_leaf, narrow_leaf)
        self.assertTrue(check["available"])
        self.assertEqual(check["status"], "likely_different_view")
        self.assertFalse(check["identity_proven"])
        self.assertIn("aspect_ratio_mismatch", check["mismatch_reasons"])

        # Even if user confirms same leaf, strong view mismatch forces inconclusive.
        res_mismatch = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(),
            followup_meta=_eligible_meta(leaf_continuity="user_confirmed_same_leaf"),
            continuity_check=check,
        )
        self.assertEqual(res_mismatch.status, "inconclusive")
        self.assertFalse(res_mismatch.comparability["checks"]["no_major_view_mismatch"])
        self.assertIn("possible_different_leaf_or_view", res_mismatch.warnings)
        self.assertFalse(res_mismatch.continuity["identity_proven"])

    def test_same_image_and_same_leaf_different_lighting(self) -> None:
        leaf_normal = _synthetic_leaf_png(axes=(72, 52), brightness_scale=1.0)
        check_same = assess_leaf_view_continuity(leaf_normal, leaf_normal)
        self.assertTrue(check_same["available"])
        self.assertEqual(check_same["status"], "no_major_mismatch_detected")
        self.assertFalse(check_same["identity_proven"])

        # Same leaf under noticeably darker lighting + slight shift/rotation.
        leaf_relit = _synthetic_leaf_png(
            axes=(72, 52),
            angle=12.0,
            brightness_scale=0.68,
            offset=(8, -6),
        )
        check_relit = assess_leaf_view_continuity(leaf_normal, leaf_relit)
        self.assertTrue(check_relit["available"])
        self.assertEqual(check_relit["status"], "no_major_mismatch_detected")
        self.assertFalse(check_relit["identity_proven"])

        # Valid user-confirmed same-leaf comparison with compatible metrics still works.
        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80, mean_brightness=125.0)
        f = _metrics(discolored_area_pct=9.0, green_tissue_ratio=0.88, mean_brightness=105.0)
        res = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(),
            followup_meta=_eligible_meta(leaf_continuity="user_confirmed_same_leaf"),
            continuity_check=check_relit,
        )
        self.assertEqual(res.status, "visual_improvement_observed")
        self.assertTrue(res.comparability["checks"]["no_major_view_mismatch"])
        self.assertFalse(res.continuity["identity_proven"])

    def test_uncertain_or_unavailable_continuity_check_warns(self) -> None:
        leaf = _synthetic_leaf_png(axes=(70, 52))
        flat_buf = BytesIO()
        Image.new("RGB", (240, 240), color=(210, 210, 210)).save(flat_buf, format="PNG")
        check_unavail = assess_leaf_view_continuity(leaf, flat_buf.getvalue())
        self.assertFalse(check_unavail["available"])
        self.assertEqual(check_unavail["status"], "unavailable")
        self.assertFalse(check_unavail["identity_proven"])

        b = _metrics(discolored_area_pct=15.0, green_tissue_ratio=0.80)
        f = _metrics(discolored_area_pct=9.0, green_tissue_ratio=0.88)
        res = compare_visual_observations(
            b,
            f,
            baseline_meta=_eligible_meta(),
            followup_meta=_eligible_meta(leaf_continuity="user_confirmed_same_leaf"),
            continuity_check=check_unavail,
        )
        self.assertIsNone(res.comparability["checks"]["no_major_view_mismatch"])
        self.assertIn("continuity_check_unavailable", res.warnings)
        self.assertFalse(res.continuity["identity_proven"])


if __name__ == "__main__":
    unittest.main()
