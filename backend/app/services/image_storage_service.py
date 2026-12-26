"""Safe local-disk image storage service for VERDANT AI recovery persistence.

Stores validated plant images outside publicly served frontend directories using
UUID4 filenames, strict path-containment checks, atomic writes (temp -> fsync ->
os.replace), and orphan cleanup. Never stores base64 payloads in SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import os
from pathlib import Path
import time
from typing import Final
import uuid

from PIL import Image, UnidentifiedImageError

from app.services.image_service import MAX_IMAGE_SIZE

BACKEND_DIR: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_DIR: Final[Path] = BACKEND_DIR / "data" / "runtime"
DEFAULT_UPLOADS_DIR: Final[Path] = DEFAULT_RUNTIME_DIR / "uploads"

ALLOWED_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {"image/jpeg", "image/png", "image/webp"}
)
FORMAT_TO_EXT_MIME: Final[dict[str, tuple[str, str]]] = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "WEBP": (".webp", "image/webp"),
}
MAX_IMAGE_PIXELS: Final[int] = 40_000_000  # Decompression-bomb guard


class ImageStorageError(RuntimeError):
    """Raised when image validation, safe path resolution, or atomic disk I/O fails."""


class ImageValidationError(ImageStorageError):
    """Raised when uploaded bytes fail MIME, size, format, or integrity checks."""


class ImageMimeMismatchError(ImageValidationError):
    """Raised when declared upload MIME type does not match decoded image format."""


@dataclass(frozen=True, slots=True)
class StoredImageInfo:
    """Metadata returned after an image is atomically persisted on disk."""

    rel_path: str
    sha256: str
    mime_type: str
    size_bytes: int
    width: int
    height: int


def compute_sha256(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


class LocalImageStorageService:
    """Atomic, traversal-safe local filesystem image store."""

    def __init__(self, root_dir: Path | None = None) -> None:
        env_runtime = os.getenv("VERDANT_RUNTIME_DIR")
        if root_dir is not None:
            resolved_root = Path(root_dir)
        elif env_runtime:
            resolved_root = Path(env_runtime) / "uploads"
        else:
            resolved_root = DEFAULT_UPLOADS_DIR
        self.root_dir = resolved_root.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _safe_resolve(self, rel_path: str) -> Path:
        """Resolve a relative storage key and guarantee strict containment inside root."""
        if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path:
            raise ImageStorageError("Invalid image storage path.")
        candidate_rel = Path(rel_path)
        if candidate_rel.is_absolute() or ".." in candidate_rel.parts:
            raise ImageStorageError("Path traversal detected in image storage path.")
        resolved = (self.root_dir / candidate_rel).resolve()
        if not resolved.is_relative_to(self.root_dir) or resolved == self.root_dir:
            raise ImageStorageError("Resolved image path escapes storage root.")
        return resolved

    def validate_and_inspect(
        self,
        image_bytes: bytes,
        declared_content_type: str | None = None,
    ) -> tuple[str, str, int, int, str]:
        """Validate size, declared MIME, decoded Pillow format, and compute SHA-256.

        Returns ``(ext, canonical_mime, width, height, sha256)``.
        """
        if not image_bytes:
            raise ImageValidationError("Empty image upload.")
        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise ImageValidationError("Image exceeds 10 MB limit.")
        if declared_content_type is not None and declared_content_type not in ALLOWED_MIME_TYPES:
            raise ImageValidationError("Only JPEG, PNG and WEBP images are supported.")

        try:
            # Check header dimensions BEFORE verify/decode without mutating global
            # Pillow state (Image.MAX_IMAGE_PIXELS), keeping validation thread-safe.
            with Image.open(BytesIO(image_bytes)) as img:
                fmt = (img.format or "").upper()
                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ImageValidationError("Invalid image dimensions.")
                if width * height > MAX_IMAGE_PIXELS:
                    raise ImageValidationError("Image dimensions exceed safe processing limits.")
                if fmt not in FORMAT_TO_EXT_MIME:
                    raise ImageValidationError(
                        f"Unsupported image format {fmt or 'unknown'}. Allowed: JPEG, PNG, WEBP."
                    )
                ext, canonical_mime = FORMAT_TO_EXT_MIME[fmt]
                if declared_content_type is not None and declared_content_type != canonical_mime:
                    raise ImageMimeMismatchError(
                        f"Declared Content-Type {declared_content_type!r} does not match "
                        f"decoded image format {canonical_mime!r}."
                    )
                img.verify()
        except ImageValidationError:
            raise
        except Image.DecompressionBombError as exc:
            raise ImageValidationError("Image dimensions exceed safe processing limits.") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError("Invalid or unsupported image file.") from exc

        return ext, canonical_mime, int(width), int(height), compute_sha256(image_bytes)

    def _write_atomic(self, final_path: Path, data: bytes) -> None:
        """Write bytes atomically using temp file -> flush -> fsync -> os.replace."""
        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = final_path.parent / f".tmp-{uuid.uuid4().hex}"
        try:
            with open(tmp_path, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, final_path)
        except Exception as exc:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise ImageStorageError(f"Failed to persist image file: {exc}") from exc

    def save_image(
        self,
        image_bytes: bytes,
        declared_content_type: str | None = None,
    ) -> StoredImageInfo:
        """Validate and atomically save image bytes under a UUID4 relative path."""
        ext, canonical_mime, width, height, sha256 = self.validate_and_inspect(
            image_bytes, declared_content_type=declared_content_type
        )
        now = datetime.now(timezone.utc)
        rel_path = f"{now.year:04d}/{now.month:02d}/{uuid.uuid4().hex}{ext}"
        final_path = self._safe_resolve(rel_path)
        self._write_atomic(final_path, image_bytes)
        return StoredImageInfo(
            rel_path=rel_path,
            sha256=sha256,
            mime_type=canonical_mime,
            size_bytes=len(image_bytes),
            width=width,
            height=height,
        )

    def read_image(self, rel_path: str) -> bytes:
        """Read image bytes safely by relative storage path."""
        target = self._safe_resolve(rel_path)
        if not target.is_file():
            raise FileNotFoundError("Stored image not found.")
        return target.read_bytes()

    def exists(self, rel_path: str) -> bool:
        """Check whether a safely contained relative path exists on disk."""
        target = self._safe_resolve(rel_path)
        return target.is_file()

    def delete_image(self, rel_path: str) -> bool:
        """Best-effort safe delete for rollback or maintenance cleanup."""
        try:
            target = self._safe_resolve(rel_path)
        except ImageStorageError:
            return False
        if not target.is_file():
            return False
        try:
            target.unlink()
            return True
        except OSError:
            return False

    def cleanup_orphaned_images(
        self,
        referenced_rel_paths: set[str],
        grace_seconds: float = 3600.0,
    ) -> int:
        """Delete stale ``.tmp-*`` files and unreferenced files older than ``grace_seconds``."""
        if not self.root_dir.exists():
            return 0
        now = time.time()
        normalized_refs = {p.replace("\\", "/") for p in referenced_rel_paths}
        removed = 0
        for file_path in list(self.root_dir.rglob("*")):
            if not file_path.is_file():
                continue
            try:
                rel = file_path.relative_to(self.root_dir).as_posix()
                age = now - file_path.stat().st_mtime
                if age < grace_seconds:
                    continue
                is_temp = file_path.name.startswith(".tmp-")
                if is_temp or rel not in normalized_refs:
                    file_path.unlink()
                    removed += 1
            except OSError:
                continue
        return removed
