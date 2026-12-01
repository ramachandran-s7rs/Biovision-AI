"""Threshold, clean, split touching objects, and label a microscopy image."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy import ndimage as ndi

from services.preprocessing import to_grayscale


@dataclass(frozen=True)
class SegmentationResult:
    gray: np.ndarray
    binary_mask: np.ndarray
    labels: np.ndarray
    threshold: float
    object_count: int


def segment_cells(image: np.ndarray, *, polarity: str = "Dark objects", threshold_method: str = "Otsu",
                  threshold_offset: float = 0.0, adaptive_block_size: int = 31,
                  min_area: int = 20, opening_radius: int = 1, closing_radius: int = 1,
                  peak_distance: int = 8, use_watershed: bool = True) -> SegmentationResult:
    """Classical segmentation; watershed peaks split touching foreground components."""
    gray = to_grayscale(image)
    if gray.size == 0 or int(gray.min()) == int(gray.max()):
        empty = np.zeros(gray.shape, dtype=bool)
        return SegmentationResult(gray, empty, empty.astype(np.int32), 0.0, 0)
    threshold_type = cv2.THRESH_BINARY_INV if polarity == "Dark objects" else cv2.THRESH_BINARY
    if threshold_method == "Adaptive Gaussian":
        block = max(3, int(adaptive_block_size) | 1)
        raw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    threshold_type, block, float(threshold_offset)) > 0
        threshold_value = float("nan")
    else:
        otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold_value = float(np.clip(otsu + threshold_offset, 0, 255))
        raw = (gray <= threshold_value if polarity == "Dark objects" else gray > threshold_value)
    binary = raw.astype(np.uint8)
    if opening_radius > 0:
        k = 2 * int(opening_radius) + 1
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if closing_radius > 0:
        k = 2 * int(closing_radius) + 1
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    components, component_labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    cleaned = np.zeros_like(binary, dtype=bool)
    for label_id in range(1, components):
        if stats[label_id, cv2.CC_STAT_AREA] >= max(1, int(min_area)):
            cleaned[component_labels == label_id] = True
    if not cleaned.any():
        labels = np.zeros(gray.shape, dtype=np.int32)
    elif use_watershed:
        distance = ndi.distance_transform_edt(cleaned)
        coords = peak_local_max(distance, labels=cleaned, min_distance=max(1, int(peak_distance)),
                                exclude_border=False)
        markers = np.zeros(gray.shape, dtype=np.int32)
        for i, (row, col) in enumerate(coords, start=1):
            markers[row, col] = i
        if not markers.any():
            markers, _ = ndi.label(cleaned)
        labels = watershed(-distance, markers, mask=cleaned).astype(np.int32)
    else:
        _, labels = cv2.connectedComponents(cleaned.astype(np.uint8), 8)
        labels = labels.astype(np.int32)
    # Ensure contiguous positive IDs after watershed.
    unique = np.unique(labels)
    unique = unique[unique > 0]
    remap = np.zeros(int(labels.max()) + 1 if labels.size else 1, dtype=np.int32)
    for new_id, old_id in enumerate(unique, 1):
        remap[old_id] = new_id
    labels = remap[labels]
    return SegmentationResult(gray=gray, binary_mask=cleaned, labels=labels,
                              threshold=threshold_value, object_count=int(labels.max()))
