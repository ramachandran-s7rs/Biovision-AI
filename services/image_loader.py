"""Image decoding and display helpers. Quantitative arrays retain source values."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_FORMATS = {"PNG", "JPEG", "TIFF", "BMP"}
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class ImageValidationError(ValueError):
    """Raised when uploaded content is not a supported, decodable image."""


@dataclass(frozen=True)
class ImageData:
    pixels: np.ndarray
    display: np.ndarray
    width: int
    height: int
    channels: int
    image_format: str
    mode: str


def load_image(source: bytes | bytearray | BytesIO, filename: str = "image") -> ImageData:
    """Decode the first frame while retaining original pixel values and dtype."""
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in SUPPORTED_SUFFIXES:
        raise ImageValidationError(f"Unsupported file extension: {suffix}")
    try:
        image = Image.open(BytesIO(bytes(source)))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("The uploaded file is not a valid image.") from exc
    image_format = (image.format or "").upper()
    if image_format not in SUPPORTED_FORMATS:
        raise ImageValidationError(f"Unsupported image format: {image_format or 'unknown'}")

    if image.mode in {"1", "P", "PA", "CMYK", "YCbCr"}:
        image = image.convert("RGB")
    pixels = np.asarray(image)
    if pixels.size == 0 or pixels.ndim not in (2, 3):
        raise ImageValidationError("The image must contain a non-empty 2D image or color image.")
    if pixels.ndim == 3 and pixels.shape[2] not in (2, 3, 4):
        raise ImageValidationError("The image has an unsupported channel layout.")
    if pixels.ndim == 3 and pixels.shape[2] in (2, 4):
        # Keep source values for analysis; alpha is excluded from display and intensity.
        pixels = pixels[..., :1] if pixels.shape[2] == 2 else pixels[..., :3]
    channels = 1 if pixels.ndim == 2 else int(pixels.shape[2])
    display = _display_pixels(pixels)
    return ImageData(pixels=pixels.copy(), display=display, width=int(pixels.shape[1]),
                     height=int(pixels.shape[0]), channels=channels,
                     image_format=image_format, mode=image.mode)


def _display_pixels(pixels: np.ndarray) -> np.ndarray:
    """Convert values to an 8-bit display image without changing analysis data."""
    arr = np.asarray(pixels)
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.integer) and arr.dtype.itemsize > 1:
        # Scale the display copy to observed range; retain source values for analysis.
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255.0
    elif np.issubdtype(arr.dtype, np.floating):
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        arr = (arr.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)
