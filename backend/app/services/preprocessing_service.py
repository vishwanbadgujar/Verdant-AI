"""Image preprocessing service for preparing plant images for model inference.

This module is intentionally decoupled from image validation
(``app.services.image_service``). It converts raw validated image bytes into
aspect-ratio-preserved, letterbox-padded, normalized RGB NumPy arrays ready
for future PyTorch inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Final

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_TARGET_SIZE: Final[tuple[int, int]] = (224, 224)  # (height, width)
DEFAULT_PAD_COLOR: Final[tuple[int, int, int]] = (0, 0, 0)  # RGB black


class ImagePreprocessingError(ValueError):
    """Raised when an image cannot be decoded or preprocessed."""


@dataclass(frozen=True, slots=True)
class PreprocessedImage:
    """Container holding a preprocessed image array and geometric metadata.

    Attributes:
        array: Normalized ``float32`` RGB NumPy array with values in ``[0.0, 1.0]``.
            Shape is ``(3, H, W)`` when ``channel_first=True`` or ``(H, W, 3)``
            when ``channel_first=False``.
        original_size: Original decoded image dimensions as ``(height, width)``.
        target_size: Output canvas dimensions as ``(height, width)``.
        resized_size: Unpadded resized content dimensions as ``(height, width)``.
        padding: Applied border padding as ``(top, bottom, left, right)`` in pixels.
        scale: Uniform scaling factor applied to preserve aspect ratio.
    """

    array: np.ndarray
    original_size: tuple[int, int]
    target_size: tuple[int, int]
    resized_size: tuple[int, int]
    padding: tuple[int, int, int, int]
    scale: float


def _validate_target_size(target_size: tuple[int, int]) -> tuple[int, int]:
    """Validate and return ``(height, width)`` target dimensions."""
    if not isinstance(target_size, tuple) or len(target_size) != 2:
        raise ImagePreprocessingError(
            "target_size must be a 2-tuple of positive integers (height, width)."
        )
    height, width = target_size
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height <= 0
        or width <= 0
    ):
        raise ImagePreprocessingError(
            f"target_size values must be positive integers, got {target_size!r}."
        )
    return height, width


def _validate_pad_color(pad_color: tuple[int, int, int]) -> tuple[int, int, int]:
    """Validate and return an RGB ``(R, G, B)`` padding color tuple."""
    if not isinstance(pad_color, tuple) or len(pad_color) != 3:
        raise ImagePreprocessingError(
            "pad_color must be a 3-tuple of integers in [0, 255] (R, G, B)."
        )
    for channel in pad_color:
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 255:
            raise ImagePreprocessingError(
                f"pad_color channels must be integers in [0, 255], got {pad_color!r}."
            )
    return pad_color


def _convert_to_rgb(image: Image.Image, pad_color: tuple[int, int, int]) -> Image.Image:
    """Convert any supported Pillow image mode cleanly into 8-bit RGB.

    Alpha-bearing images (``RGBA``, ``LA``, ``PA``, or palette images with
    transparency metadata) are composited over ``pad_color`` so transparent
    pixels do not introduce undefined background colors.
    """
    if image.mode == "RGB":
        return image

    has_alpha = image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, pad_color)
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background

    if image.mode.startswith("I;16"):
        raw = np.array(image, dtype=np.float32)
        scaled = np.clip(raw / 257.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(scaled, mode="L").convert("RGB")

    return image.convert("RGB")


def decode_image_to_rgb(
    image_bytes: bytes,
    pad_color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
) -> np.ndarray:
    """Decode raw image bytes into a ``uint8`` RGB NumPy array ``(H, W, 3)``.

    Applies EXIF orientation correction and converts grayscale, alpha-channel,
    palette, and other supported modes to 3-channel RGB.

    Args:
        image_bytes: Raw encoded image bytes (e.g. JPEG, PNG, WebP).
        pad_color: RGB background color used when compositing transparent pixels.

    Returns:
        NumPy array of shape ``(height, width, 3)`` and dtype ``np.uint8`` in RGB order.

    Raises:
        ImagePreprocessingError: If input bytes are empty, invalid, corrupted,
            unsupported, or exceed Pillow's decompression safety limit.
    """
    valid_pad_color = _validate_pad_color(pad_color)

    if not isinstance(image_bytes, (bytes, bytearray)):
        raise ImagePreprocessingError("image_bytes must be a bytes-like object.")
    if not image_bytes:
        raise ImagePreprocessingError("Cannot preprocess empty image bytes.")

    try:
        with Image.open(BytesIO(image_bytes)) as opened:
            # Apply EXIF rotation before reading pixel dimensions.
            transposed = ImageOps.exif_transpose(opened)
            # Force full decode so truncated/corrupted payloads fail immediately.
            transposed.load()
            rgb_image = _convert_to_rgb(transposed, valid_pad_color)
            rgb_array = np.array(rgb_image, dtype=np.uint8, copy=True)
    except Image.DecompressionBombError as exc:
        raise ImagePreprocessingError("Image exceeds safe pixel count limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImagePreprocessingError(f"Failed to decode image bytes: {exc}") from exc

    if rgb_array.ndim != 3 or rgb_array.shape[2] != 3 or rgb_array.shape[0] == 0 or rgb_array.shape[1] == 0:
        raise ImagePreprocessingError(
            f"Decoded image has invalid shape {rgb_array.shape}; expected (H, W, 3)."
        )

    return rgb_array


def letterbox_resize(
    image: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    pad_color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int, int, int], float]:
    """Resize an RGB image to ``target_size`` while preserving aspect ratio via padding.

    Uses ``cv2.INTER_AREA`` when downscaling (minimizes aliasing) and
    ``cv2.INTER_CUBIC`` when upscaling. Padding is centered around the resized
    image using constant border fill.

    Args:
        image: Input RGB image array of shape ``(H, W, 3)``.
        target_size: Output canvas size as ``(height, width)``.
        pad_color: RGB fill color ``(R, G, B)`` for padding borders.

    Returns:
        A 4-tuple of:
        - ``padded_image``: Array of shape ``(target_h, target_w, 3)``.
        - ``resized_size``: Unpadded content dimensions as ``(new_h, new_w)``.
        - ``padding``: Border sizes as ``(top, bottom, left, right)``.
        - ``scale``: Uniform scaling factor applied to the original image.

    Raises:
        ImagePreprocessingError: If inputs are malformed or OpenCV resizing fails.
    """
    target_h, target_w = _validate_target_size(target_size)
    valid_pad_color = _validate_pad_color(pad_color)

    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ImagePreprocessingError(
            "image must be a 3-channel NumPy array with shape (H, W, 3)."
        )

    orig_h, orig_w = image.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ImagePreprocessingError(
            f"image must have positive height and width, got ({orig_h}, {orig_w})."
        )

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = max(1, min(target_w, int(round(orig_w * scale))))
    new_h = max(1, min(target_h, int(round(orig_h * scale))))

    try:
        if (new_h, new_w) == (orig_h, orig_w):
            resized = image.copy()
        else:
            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

        pad_left = (target_w - new_w) // 2
        pad_right = target_w - new_w - pad_left
        pad_top = (target_h - new_h) // 2
        pad_bottom = target_h - new_h - pad_top

        if pad_top or pad_bottom or pad_left or pad_right:
            padded = cv2.copyMakeBorder(
                resized,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_CONSTANT,
                value=valid_pad_color,
            )
        else:
            padded = resized
    except cv2.error as exc:
        raise ImagePreprocessingError(f"OpenCV image resize/pad failed: {exc}") from exc

    return padded, (new_h, new_w), (pad_top, pad_bottom, pad_left, pad_right), float(scale)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize an 8-bit image array from ``[0, 255]`` to ``float32`` in ``[0.0, 1.0]``.

    Args:
        image: Input NumPy array with pixel values in ``[0, 255]``.

    Returns:
        ``float32`` NumPy array clipped to ``[0.0, 1.0]``.

    Raises:
        ImagePreprocessingError: If input is not a valid non-empty NumPy array.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImagePreprocessingError("image must be a non-empty NumPy array.")

    normalized = image.astype(np.float32) / 255.0
    np.clip(normalized, 0.0, 1.0, out=normalized)
    return normalized


def preprocess_image_with_metadata(
    image_bytes: bytes,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    pad_color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
    channel_first: bool = True,
) -> PreprocessedImage:
    """Run the full preprocessing pipeline and return both array and geometry metadata.

    Pipeline steps:
        1. Decode bytes with Pillow, apply EXIF orientation, and convert to RGB.
        2. Resize while preserving aspect ratio and pad to ``target_size``.
        3. Normalize pixel values to ``float32`` in ``[0.0, 1.0]``.
        4. Convert to C-contiguous ``(C, H, W)`` layout (for PyTorch) by default,
           or ``(H, W, C)`` when ``channel_first=False``.

    Args:
        image_bytes: Validated raw image bytes (JPEG, PNG, WebP, etc.).
        target_size: Target canvas dimensions as ``(height, width)``.
            Defaults to ``(224, 224)``.
        pad_color: RGB padding color ``(R, G, B)`` used for letterboxing and
            alpha compositing. Defaults to black ``(0, 0, 0)``.
        channel_first: If ``True``, return shape ``(3, H, W)`` suitable for
            ``torch.from_numpy``. If ``False``, return shape ``(H, W, 3)``.

    Returns:
        ``PreprocessedImage`` containing the processed array and transform metadata.

    Raises:
        ImagePreprocessingError: If decoding, validation of arguments, resizing,
            or normalization fails.
    """
    validated_target_size = _validate_target_size(target_size)
    validated_pad_color = _validate_pad_color(pad_color)

    rgb_array = decode_image_to_rgb(image_bytes, pad_color=validated_pad_color)
    original_size = (int(rgb_array.shape[0]), int(rgb_array.shape[1]))

    padded, resized_size, padding, scale = letterbox_resize(
        rgb_array,
        target_size=validated_target_size,
        pad_color=validated_pad_color,
    )
    normalized = normalize_image(padded)

    if channel_first:
        output = np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)))
    else:
        output = np.ascontiguousarray(normalized)

    return PreprocessedImage(
        array=output,
        original_size=original_size,
        target_size=validated_target_size,
        resized_size=resized_size,
        padding=padding,
        scale=scale,
    )


def preprocess_image(
    image_bytes: bytes,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    pad_color: tuple[int, int, int] = DEFAULT_PAD_COLOR,
    channel_first: bool = True,
) -> np.ndarray:
    """Preprocess validated plant image bytes for future PyTorch model inference.

    Args:
        image_bytes: Validated raw image bytes (JPEG, PNG, WebP, etc.).
        target_size: Target canvas dimensions as ``(height, width)``.
            Defaults to ``(224, 224)``.
        pad_color: RGB padding color ``(R, G, B)`` used for letterboxing and
            alpha compositing. Defaults to black ``(0, 0, 0)``.
        channel_first: If ``True``, returns a C-contiguous ``(3, H, W)`` array
            ready for PyTorch (``torch.from_numpy(arr).unsqueeze(0)``).
            If ``False``, returns ``(H, W, 3)``.

    Returns:
        Normalized ``float32`` RGB NumPy array with values strictly in ``[0.0, 1.0]``.

    Raises:
        ImagePreprocessingError: If decoding, argument validation, or image
            processing fails.
    """
    return preprocess_image_with_metadata(
        image_bytes=image_bytes,
        target_size=target_size,
        pad_color=pad_color,
        channel_first=channel_first,
    ).array
