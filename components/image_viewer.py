from __future__ import annotations

import cv2
import numpy as np


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    """Create a deterministic pseudocolor label image for visualization."""
    lab = np.asarray(labels, dtype=np.int32)
    rng = np.random.default_rng(42)
    colors = rng.integers(60, 256, size=(int(lab.max()) + 1, 3), dtype=np.uint8)
    colors[0] = 0
    return colors[lab]


def segmentation_overlay(image: np.ndarray, labels: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    base = np.asarray(image)
    if base.ndim == 2:
        base = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif base.shape[2] == 1:
        base = cv2.cvtColor(base[..., 0].astype(np.uint8), cv2.COLOR_GRAY2RGB)
    else:
        base = base[..., :3]
    base = base.astype(np.uint8)
    color = colorize_labels(labels)
    mask = np.asarray(labels) > 0
    result = base.copy()
    result[mask] = (base[mask] * (1 - alpha) + color[mask] * alpha).astype(np.uint8)
    borders = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                               np.ones((3, 3), dtype=np.uint8)) > 0
    result[borders] = (255, 40, 40)
    return result
