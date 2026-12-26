import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from io import BytesIO

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MIN_WIDTH = 128
MIN_HEIGHT = 128

def validate_image(image_bytes: bytes):
    if not image_bytes:
        return {"valid": False, "reason": "Empty image"}

    if len(image_bytes) > MAX_IMAGE_SIZE:
        return {"valid": False, "reason": "Image exceeds 10 MB limit"}

    try:
        image = Image.open(BytesIO(image_bytes))
        image.verify()

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image_array = np.array(image)

        height, width = image_array.shape[:2]

        if width < MIN_WIDTH or height < MIN_HEIGHT:
            return {
                "valid": False,
                "reason": "Image resolution is too low"
            }

        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

        return {
            "valid": True,
            "width": width,
            "height": height,
            "blur_score": round(float(blur_score), 2),
            "quality_warning": bool(blur_score < 50)
        }

    except (UnidentifiedImageError, OSError, ValueError):
        return {"valid": False, "reason": "Invalid or unsupported image"}
