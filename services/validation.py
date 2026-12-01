"""Ground-truth mask loading and segmentation validation metrics."""
from __future__ import annotations

from io import BytesIO
from pathlib import PurePosixPath
import zipfile

import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.measure import label


MAX_MASK_PIXELS = 100_000_000
MAX_ZIP_BYTES = 100 * 1024 * 1024
MAX_ZIP_ENTRIES = 10_000


class ValidationInputError(ValueError):
    pass


def _hungarian_max(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-weight one-to-one rectangular assignment using the Hungarian method."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError("Assignment weights must be a matrix.")
    n_rows, n_cols = weights.shape
    if not n_rows or not n_cols:
        return np.array([], dtype=int), np.array([], dtype=int)
    transposed = n_rows > n_cols
    matrix = weights.T if transposed else weights
    n, m = matrix.shape  # n <= m
    cost = -matrix
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    matched_row = np.zeros(m + 1, dtype=int)
    previous = np.zeros(m + 1, dtype=int)
    for row in range(1, n + 1):
        matched_row[0] = row
        col0 = 0
        min_cost = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[col0] = True
            row0 = matched_row[col0]
            delta, col1 = np.inf, 0
            for col in range(1, m + 1):
                if not used[col]:
                    current = cost[row0 - 1, col - 1] - u[row0] - v[col]
                    if current < min_cost[col]:
                        min_cost[col], previous[col] = current, col0
                    if min_cost[col] < delta:
                        delta, col1 = min_cost[col], col
            for col in range(m + 1):
                if used[col]:
                    u[matched_row[col]] += delta
                    v[col] -= delta
                else:
                    min_cost[col] -= delta
            col0 = col1
            if matched_row[col0] == 0:
                break
        while True:
            col1 = previous[col0]
            matched_row[col0] = matched_row[col1]
            col0 = col1
            if col0 == 0:
                break
    rows, cols = [], []
    for col in range(1, m + 1):
        if matched_row[col]:
            rows.append(matched_row[col] - 1)
            cols.append(col - 1)
    rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    return (cols, rows) if transposed else (rows, cols)


def _decode_mask(data: bytes, name: str) -> np.ndarray:
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            if image.format != "PNG":
                raise ValidationInputError(f"{name}: annotation must be a PNG image.")
            arr = np.asarray(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, ValidationInputError):
            raise
        raise ValidationInputError(f"{name}: invalid PNG annotation.") from exc
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (3, 4)):
        raise ValidationInputError(f"{name}: expected grayscale, RGB, or RGBA mask.")
    if arr.shape[0] * arr.shape[1] > MAX_MASK_PIXELS:
        raise ValidationInputError(f"{name}: mask exceeds the 100-megapixel safety limit.")
    # For RGB(A) annotations, any nonzero color channel denotes foreground; alpha is ignored.
    return np.any(arr[..., :3] != 0, axis=2) if arr.ndim == 3 else arr != 0


def load_binary_mask(data: bytes, name: str = "mask.png") -> tuple[np.ndarray, np.ndarray]:
    """Return an unchanged binary foreground interpretation and 8-connected instance labels."""
    mask = _decode_mask(data, name)
    return mask, label(mask, connectivity=2).astype(np.int32)


def load_instance_masks_zip(data: bytes, expected_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Load BBBC038's per-nucleus PNG masks; each archive PNG is one instance."""
    if len(data) > MAX_ZIP_BYTES:
        raise ValidationInputError("ZIP exceeds the 100 MB compressed-size limit.")
    try:
        archive = zipfile.ZipFile(BytesIO(data))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValidationInputError("The uploaded annotation is not a valid ZIP file.") from exc
    with archive:
        entries = archive.infolist()
        if len(entries) > MAX_ZIP_ENTRIES:
            raise ValidationInputError("ZIP contains too many entries (maximum 10,000).")
        files = []
        expanded_size = 0
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                raise ValidationInputError("ZIP contains an unsafe file path.")
            if entry.is_dir():
                continue
            if path.suffix.lower() != ".png":
                raise ValidationInputError(f"Unsupported ZIP content: {entry.filename}; only PNG masks are accepted.")
            if entry.file_size > MAX_MASK_PIXELS * 4 or entry.file_size > MAX_ZIP_BYTES:
                raise ValidationInputError(f"ZIP entry is too large: {entry.filename}.")
            expanded_size += entry.file_size
            if expanded_size > MAX_ZIP_BYTES:
                raise ValidationInputError("ZIP expands beyond the 100 MB safety limit.")
            files.append(entry)
        if not files:
            raise ValidationInputError("ZIP contains no PNG nucleus masks.")
        files.sort(key=lambda item: item.filename.casefold())
        labels = np.zeros(expected_shape, dtype=np.int32)
        for instance_id, entry in enumerate(files, start=1):
            with archive.open(entry) as stream:
                raw = stream.read(MAX_ZIP_BYTES + 1)
            if len(raw) > MAX_ZIP_BYTES:
                raise ValidationInputError(f"ZIP entry is too large: {entry.filename}.")
            mask = _decode_mask(raw, entry.filename)
            if mask.shape != expected_shape:
                raise ValidationInputError(f"{entry.filename}: dimensions {mask.shape} do not match image {expected_shape}.")
            if not mask.any():
                continue
            if np.any(mask & (labels != 0)):
                raise ValidationInputError("Individual ZIP masks overlap; BBBC038 per-nucleus annotations should not overlap.")
            labels[mask] = instance_id
    return labels > 0, labels


def validate_masks(prediction: np.ndarray, reference: np.ndarray,
                   prediction_labels: np.ndarray | None = None,
                   reference_labels: np.ndarray | None = None,
                   iou_threshold: float = 0.5) -> dict[str, float | int]:
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.ndim != 2 or ref.ndim != 2:
        raise ValidationInputError("Prediction and reference masks must be 2D.")
    if pred.shape != ref.shape:
        raise ValidationInputError(f"Mask dimensions differ: prediction {pred.shape}, reference {ref.shape}.")
    if not 0 <= iou_threshold <= 1:
        raise ValidationInputError("IoU matching threshold must be between 0 and 1.")
    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred & ~ref))
    fn = int(np.count_nonzero(~pred & ref))
    dice_den, iou_den = 2 * tp + fp + fn, tp + fp + fn
    dice = 1.0 if dice_den == 0 else 2 * tp / dice_den
    iou = 1.0 if iou_den == 0 else tp / iou_den
    precision = tp / (tp + fp) if tp + fp else (1.0 if tp + fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else (1.0 if tp + fp == 0 else 0.0)

    pl = np.asarray(prediction_labels) if prediction_labels is not None else label(pred, connectivity=2)
    rl = np.asarray(reference_labels) if reference_labels is not None else label(ref, connectivity=2)
    if pl.shape != pred.shape or rl.shape != ref.shape:
        raise ValidationInputError("Instance label dimensions must match their masks.")
    pids, rids = np.unique(pl[pl > 0]), np.unique(rl[rl > 0])
    ious = np.zeros((len(rids), len(pids)), dtype=float)
    for ri, rid in enumerate(rids):
        rm = rl == rid
        for pi, pid in enumerate(pids):
            pm = pl == pid
            intersection = np.count_nonzero(rm & pm)
            union = np.count_nonzero(rm | pm)
            ious[ri, pi] = intersection / union if union else 0.0
    matches = 0
    if ious.size:
        # Maximize valid match count first, then use IoU to break ties.
        valid = ious >= iou_threshold
        weights = valid.astype(float) * (1.0 + ious / (min(ious.shape) + 1.0))
        rows, cols = _hungarian_max(weights)
        matches = int(np.count_nonzero(ious[rows, cols] >= iou_threshold))
    ref_count, pred_count = len(rids), len(pids)
    missed, false_pos = ref_count - matches, pred_count - matches
    obj_precision = matches / pred_count if pred_count else (1.0 if ref_count == 0 else 0.0)
    obj_recall = matches / ref_count if ref_count else (1.0 if pred_count == 0 else 0.0)
    obj_f1 = 2 * obj_precision * obj_recall / (obj_precision + obj_recall) if obj_precision + obj_recall else 0.0
    return {"dice": float(dice), "iou": float(iou), "pixel_precision": float(precision),
            "pixel_recall": float(recall), "true_positive_pixels": tp,
            "false_positive_pixels": fp, "false_negative_pixels": fn,
            "reference_nuclei": int(ref_count), "predicted_nuclei": int(pred_count),
            "matched_nuclei": matches, "missed_nuclei": int(missed),
            "false_positive_nuclei": int(false_pos), "object_precision": float(obj_precision),
            "object_recall": float(obj_recall), "object_f1": float(obj_f1),
            "matching_iou_threshold": float(iou_threshold)}


def comparison_overlay(image: np.ndarray, prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """RGB overlay: green=TP, red=FP, blue=FN, background=grayscale source."""
    base = np.asarray(image)
    if base.ndim == 2:
        base = np.repeat(base[..., None], 3, axis=2)
    elif base.ndim == 3 and base.shape[2] == 1:
        base = np.repeat(base, 3, axis=2)
    else:
        base = base[..., :3]
    if base.dtype != np.uint8:
        lo, hi = float(base.min()), float(base.max())
        base = ((base.astype(float) - lo) / max(hi - lo, 1.0) * 255).astype(np.uint8)
    out = base.copy()
    p, r = np.asarray(prediction, bool), np.asarray(reference, bool)
    if p.shape != r.shape or p.shape != base.shape[:2]:
        raise ValidationInputError("Image and comparison masks must have identical dimensions.")
    out[p & r] = (0, 220, 0)
    out[p & ~r] = (255, 40, 40)
    out[r & ~p] = (40, 100, 255)
    return out
