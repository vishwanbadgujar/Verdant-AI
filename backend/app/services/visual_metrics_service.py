"""Conservative OpenCV-based visual leaf metrics service for VERDANT AI.

Computes deterministic, descriptive image metrics (leaf mask coverage,
green-tissue ratio, visible discolored area percentage, lesion region count,
mean brightness, and blur score) for longitudinal visual tracking.

Design principles:
  - Strictly decoupled from AI classification, softmax confidence, and health scores.
  - Never fabricates metrics when image quality or segmentation confidence is low.
  - Never assumes every green pixel region is a valid leaf.
  - Explicitly states that color/texture shifts do not prove biological recovery.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Final

import cv2
import numpy as np

from app.services.image_service import MAX_IMAGE_SIZE, MIN_HEIGHT, MIN_WIDTH
from app.services.preprocessing_service import ImagePreprocessingError, decode_image_to_rgb

METHOD_VERSION: Final[str] = "opencv_hsv_lab_v1"
MAX_ANALYSIS_DIM: Final[int] = 512

# Conservative quality & segmentation thresholds (versioned with METHOD_VERSION).
MIN_MEAN_BRIGHTNESS: Final[float] = 35.0
MAX_MEAN_BRIGHTNESS: Final[float] = 235.0
MIN_BLUR_SCORE: Final[float] = 50.0
MIN_GLOBAL_GRAY_STD: Final[float] = 10.0
MIN_LEAF_GRAY_STD: Final[float] = 6.0
MIN_LEAF_COVERAGE: Final[float] = 0.08
MIN_LEAF_SOLIDITY: Final[float] = 0.25
MIN_ANCHOR_RATIO_IN_MASK: Final[float] = 0.30
MAX_DEEP_SHADOW_RATIO_IN_MASK: Final[float] = 0.35
WARN_DEEP_SHADOW_RATIO_IN_MASK: Final[float] = 0.15
WARN_UNEVEN_LIGHTING_GRID_STD: Final[float] = 55.0
MAX_SEVERE_DARK_FRAME_RATIO: Final[float] = 0.60
MIN_LESION_ABS_PIXELS: Final[int] = 12
MIN_LESION_REL_FRACTION: Final[float] = 0.001

DISCLAIMER: Final[str] = (
    "Visual color and texture metrics are descriptive image estimates only. "
    "They are separate from AI classification confidence and do not independently "
    "prove biological recovery, disease identity, or severity."
)


@dataclass(frozen=True, slots=True)
class VisualMetricsResult:
    """Structured output of conservative OpenCV visual leaf analysis."""

    available: bool
    status: str  # "ok" | "unreliable" | "unavailable"
    reason: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    leaf_mask_coverage: float | None = None
    green_tissue_ratio: float | None = None
    discolored_area_pct: float | None = None
    lesion_region_count: int | None = None
    mean_brightness: float | None = None
    blur_score: float | None = None
    shadow_ratio_in_mask: float | None = None
    unclassified_ratio_in_mask: float | None = None
    method_version: str = METHOD_VERSION
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


def _unavailable(
    status: str,
    reason: str,
    *,
    mean_brightness: float | None = None,
    blur_score: float | None = None,
    warnings: tuple[str, ...] = (),
    shadow_ratio_in_mask: float | None = None,
) -> VisualMetricsResult:
    """Build an explicit unreliable/unavailable response with no fabricated leaf metrics."""
    return VisualMetricsResult(
        available=False,
        status=status,
        reason=reason,
        warnings=warnings,
        mean_brightness=mean_brightness,
        blur_score=blur_score,
        shadow_ratio_in_mask=shadow_ratio_in_mask,
    )


def _resize_for_analysis(rgb: np.ndarray, max_dim: int = MAX_ANALYSIS_DIM) -> np.ndarray:
    """Downscale large images proportionally so kernels and thresholds stay consistent."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return rgb
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _spatial_lighting_std(gray: np.ndarray, grid: int = 3) -> float:
    """Compute std dev of mean brightness across a ``grid × grid`` spatial partition."""
    h, w = gray.shape[:2]
    cell_h = max(1, h // grid)
    cell_w = max(1, w // grid)
    means: list[float] = []
    for r in range(grid):
        for c in range(grid):
            y0 = r * cell_h
            x0 = c * cell_w
            y1 = h if r == grid - 1 else (r + 1) * cell_h
            x1 = w if c == grid - 1 else (c + 1) * cell_w
            means.append(float(gray[y0:y1, x0:x1].mean()))
    return float(np.std(means))


def _segment_leaf_conservative(
    hsv: np.ndarray,
    lab: np.ndarray,
    gray: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, str | None]:
    """Conservatively segment a single primary leaf region via HSV + CIELAB + hole fill.

    Returns:
        ``(leaf_mask, anchor_mask, error_reason)`` where ``leaf_mask`` is a boolean
        array or ``None`` if segmentation does not meet reliability criteria.
    """
    h_img, w_img = gray.shape[:2]
    total_pixels = float(h_img * w_img)

    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

    # Green foliage: hue in green range, meaningful saturation/value, CIELAB a* green side (< 126).
    green_anchor = (
        (h_ch >= 26)
        & (h_ch <= 92)
        & (s_ch >= 35)
        & (v_ch >= 35)
        & (a_ch < 126)
    )
    # Chlorotic yellow-green tissue attached to leaf body.
    yellow_anchor = (
        (h_ch >= 16)
        & (h_ch <= 34)
        & (s_ch >= 48)
        & (v_ch >= 55)
        & (b_ch >= 136)
    )
    anchor = (green_anchor | yellow_anchor).astype(np.uint8) * 255

    # Remove tiny background specks and bridge narrow veins/gaps.
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(anchor, cv2.MORPH_OPEN, open_kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return None, anchor > 0, "no_vegetative_region_detected"

    # Skip background label 0; pick the largest connected vegetative component.
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    largest_mask = (labels == largest_idx).astype(np.uint8) * 255

    # Fill internal holes so interior brown/black necrotic lesions remain inside the leaf mask
    # without absorbing brown soil, wood, or hands outside the leaf boundary.
    contours, _ = cv2.findContours(largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, anchor > 0, "no_leaf_contour_found"

    filled = np.zeros_like(largest_mask)
    largest_contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(filled, [largest_contour], contourIdx=-1, color=255, thickness=cv2.FILLED)

    leaf_bool = filled > 0
    leaf_pixels = int(leaf_bool.sum())
    coverage = leaf_pixels / total_pixels
    if coverage < MIN_LEAF_COVERAGE:
        return None, anchor > 0, "leaf_coverage_too_low"

    # Check shape solidity to reject thin scattered wires/grids/noise textures.
    hull = cv2.convexHull(largest_contour)
    hull_area = float(cv2.contourArea(hull))
    contour_area = float(cv2.contourArea(largest_contour))
    solidity = (contour_area / hull_area) if hull_area > 0 else 0.0
    if solidity < MIN_LEAF_SOLIDITY:
        return None, anchor > 0, "fragmented_segmentation"

    # Require enough actual green/chlorotic anchor pixels inside the filled mask so a
    # mostly non-vegetative object with a small green border is rejected.
    anchor_bool = anchor > 0
    anchor_ratio = float((leaf_bool & anchor_bool).sum()) / float(max(leaf_pixels, 1))
    if anchor_ratio < MIN_ANCHOR_RATIO_IN_MASK:
        return None, anchor_bool, "insufficient_vegetative_anchor_in_mask"

    # Real leaves have internal venation/micro-texture; reject flat solid surfaces.
    leaf_gray_std = float(gray[leaf_bool].std())
    if leaf_gray_std < MIN_LEAF_GRAY_STD:
        return None, anchor_bool, "insufficient_leaf_texture"

    return leaf_bool, anchor_bool, None


def analyze_leaf_rgb(rgb: np.ndarray) -> VisualMetricsResult:
    """Analyze a decoded ``uint8`` RGB image array ``(H, W, 3)`` deterministically."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        return _unavailable("unavailable", "invalid_rgb_array")

    h, w = rgb.shape[:2]
    if w < MIN_WIDTH or h < MIN_HEIGHT:
        return _unavailable("unavailable", "image_resolution_too_low")

    try:
        work_rgb = _resize_for_analysis(rgb, max_dim=MAX_ANALYSIS_DIM)
        gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
        mean_brightness = round(float(gray.mean()), 2)
        blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
        global_std = float(gray.std())
        dark_frame_ratio = float((gray < 30).mean())
        lighting_std = _spatial_lighting_std(gray, grid=3)

        warnings: list[str] = []
        if lighting_std > WARN_UNEVEN_LIGHTING_GRID_STD:
            warnings.append("uneven_lighting")

        if mean_brightness < MIN_MEAN_BRIGHTNESS:
            return _unavailable(
                "unreliable",
                "image_too_dark",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
            )
        if mean_brightness > MAX_MEAN_BRIGHTNESS:
            return _unavailable(
                "unreliable",
                "image_overexposed",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
            )
        if global_std < MIN_GLOBAL_GRAY_STD:
            return _unavailable(
                "unreliable",
                "solid_or_flat_image",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
            )
        if dark_frame_ratio > MAX_SEVERE_DARK_FRAME_RATIO:
            return _unavailable(
                "unreliable",
                "excessive_frame_shadow",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
            )
        if blur_score < MIN_BLUR_SCORE:
            return _unavailable(
                "unreliable",
                "image_too_blurry",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
            )

        hsv = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB)

        leaf_mask, _, seg_error = _segment_leaf_conservative(hsv, lab, gray)
        if leaf_mask is None:
            return _unavailable(
                "unreliable",
                seg_error or "segmentation_failed",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
            )

        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

        leaf_pixels = int(leaf_mask.sum())
        deep_shadow_mask = leaf_mask & (v_ch < 35)
        shadow_ratio = float(deep_shadow_mask.sum()) / float(max(leaf_pixels, 1))

        if shadow_ratio > MAX_DEEP_SHADOW_RATIO_IN_MASK:
            return _unavailable(
                "unreliable",
                "excessive_shadow_inside_leaf_mask",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
                shadow_ratio_in_mask=round(shadow_ratio, 4),
            )
        if shadow_ratio > WARN_DEEP_SHADOW_RATIO_IN_MASK:
            warnings.append("moderate_shadow_detected")

        # Exclude deep unlit shadow pixels from tissue ratios to avoid misclassifying shadows as lesions.
        valid_mask = leaf_mask & (~deep_shadow_mask)
        valid_pixels = int(valid_mask.sum())
        if valid_pixels == 0:
            return _unavailable(
                "unreliable",
                "no_lit_leaf_pixels",
                mean_brightness=mean_brightness,
                blur_score=blur_score,
                warnings=tuple(warnings),
                shadow_ratio_in_mask=round(shadow_ratio, 4),
            )

        healthy_green = (
            valid_mask
            & (h_ch >= 28)
            & (h_ch <= 90)
            & (s_ch >= 32)
            & (v_ch >= 35)
            & (a_ch < 124)
        )

        # Conservative chlorosis, necrosis, and pale-spot masks inside the valid leaf body.
        chlorosis = (
            valid_mask
            & (~healthy_green)
            & (h_ch >= 16)
            & (h_ch <= 34)
            & (s_ch >= 45)
            & (b_ch >= 134)
        )
        necrosis = (
            valid_mask
            & (~healthy_green)
            & ((h_ch <= 26) | (h_ch >= 165))
            & (s_ch >= 35)
            & (v_ch <= 215)
            & (a_ch >= 124)
        )
        dark_spot = (
            valid_mask
            & (~healthy_green)
            & (v_ch < 75)
            & (a_ch >= 123)
        )
        pale_spot = (
            valid_mask
            & (~healthy_green)
            & (s_ch < 35)
            & (v_ch >= 160)
        )
        discolored_raw = chlorosis | necrosis | dark_spot | pale_spot

        # Light morphological opening removes 1-2px sensor/JPEG speckles before counting regions.
        speckle_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        discolored_clean = cv2.morphologyEx(
            discolored_raw.astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            speckle_kernel,
        )
        discolored_bool = discolored_clean > 0

        # Count distinct visible discolored regions above a conservative minimum area.
        min_lesion_area = max(MIN_LESION_ABS_PIXELS, int(round(valid_pixels * MIN_LESION_REL_FRACTION)))
        n_comp, _, comp_stats, _ = cv2.connectedComponentsWithStats(discolored_clean, connectivity=8)
        lesion_count = sum(
            1
            for label_idx in range(1, n_comp)
            if int(comp_stats[label_idx, cv2.CC_STAT_AREA]) >= min_lesion_area
        )

        green_count = int(healthy_green.sum())
        discolored_count = int(discolored_bool.sum())
        unclassified_count = max(0, valid_pixels - green_count - discolored_count)

        coverage = float(np.clip(leaf_pixels / float(work_rgb.shape[0] * work_rgb.shape[1]), 0.0, 1.0))
        green_ratio = float(np.clip(green_count / float(valid_pixels), 0.0, 1.0))
        discolored_pct = float(np.clip(100.0 * discolored_count / float(valid_pixels), 0.0, 100.0))
        unclassified_ratio = float(np.clip(unclassified_count / float(valid_pixels), 0.0, 1.0))

        return VisualMetricsResult(
            available=True,
            status="ok",
            reason=None,
            warnings=tuple(warnings),
            leaf_mask_coverage=round(coverage, 4),
            green_tissue_ratio=round(green_ratio, 4),
            discolored_area_pct=round(discolored_pct, 2),
            lesion_region_count=int(lesion_count),
            mean_brightness=mean_brightness,
            blur_score=blur_score,
            shadow_ratio_in_mask=round(shadow_ratio, 4),
            unclassified_ratio_in_mask=round(unclassified_ratio, 4),
        )
    except cv2.error as exc:
        return _unavailable("unavailable", f"opencv_error: {exc}")


def analyze_leaf_image_bytes(image_bytes: bytes) -> VisualMetricsResult:
    """Decode raw image bytes and compute conservative visual leaf metrics.

    Reuses ``preprocessing_service.decode_image_to_rgb`` for EXIF-aware RGB decoding
    and ``image_service`` size/resolution constants. Never raises for invalid images;
    returns an explicit ``unavailable`` or ``unreliable`` result instead.
    """
    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        return _unavailable("unavailable", "empty_or_invalid_image_bytes")
    if len(image_bytes) > MAX_IMAGE_SIZE:
        return _unavailable("unavailable", "image_exceeds_10mb_limit")

    try:
        rgb = decode_image_to_rgb(bytes(image_bytes))
    except ImagePreprocessingError as exc:
        return _unavailable("unavailable", f"invalid_or_unsupported_image: {exc}")

    return analyze_leaf_rgb(rgb)
