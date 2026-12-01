"""Classical image preprocessing operations."""
from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        gray = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[..., 0]
    else:
        raise ValueError("Expected a grayscale or RGB image.")
    if gray.dtype != np.uint8:
        gray = _to_uint8(gray)
    return gray


def _to_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.integer):
        vmax = float(np.iinfo(arr.dtype).max)
        vmin = min(0.0, float(np.iinfo(arr.dtype).min))
        scaled = (arr.astype(np.float32) - vmin) / max(vmax - vmin, 1.0) * 255
    else:
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        scaled = (arr.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255
    return np.clip(scaled, 0, 255).astype(np.uint8)


def preprocess(image: np.ndarray, methods: list[str], *, gaussian_sigma: float = 1.0,
               median_kernel: int = 3, clahe_clip_limit: float = 2.0,
               clahe_grid_size: int = 8, threshold_method: str = "Otsu",
               adaptive_block_size: int = 21, adaptive_c: float = 2.0,
               morphology_kernel: int = 3, morphology_operation: str = "Opening") -> np.ndarray:
    """Apply selected operations in the order supplied; output is uint8 grayscale/binary."""
    result = to_grayscale(image)
    for method in methods:
        if method == "Grayscale conversion":
            continue
        if method == "Gaussian filter":
            result = cv2.GaussianBlur(result, (0, 0), sigmaX=float(gaussian_sigma))
        elif method == "Median filter":
            k = _odd(median_kernel)
            result = cv2.medianBlur(result, k)
        elif method == "CLAHE":
            clahe = cv2.createCLAHE(clipLimit=float(clahe_clip_limit),
                                    tileGridSize=(int(clahe_grid_size), int(clahe_grid_size)))
            result = clahe.apply(result)
        elif method in ("Otsu threshold", "Adaptive threshold"):
            if method == "Otsu threshold" or threshold_method == "Otsu":
                _, result = cv2.threshold(result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            else:
                block = max(3, _odd(adaptive_block_size))
                result = cv2.adaptiveThreshold(result, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, block, float(adaptive_c))
        elif method in ("Morphological opening", "Morphological closing"):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (_odd(morphology_kernel),) * 2)
            op = cv2.MORPH_OPEN if method.endswith("opening") else cv2.MORPH_CLOSE
            result = cv2.morphologyEx(result, op, kernel)
        else:
            raise ValueError(f"Unknown preprocessing method: {method}")
    return result


def _odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1
