from io import BytesIO
import zipfile

import numpy as np
import pytest
from PIL import Image

from services.validation import (ValidationInputError, load_binary_mask,
                                 load_instance_masks_zip, validate_masks)


def png(array):
    stream = BytesIO()
    Image.fromarray(array.astype(np.uint8) * 255).save(stream, format="PNG")
    return stream.getvalue()


def zip_masks(entries):
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, value in entries:
            archive.writestr(name, value)
    return stream.getvalue()


def test_perfect_and_disjoint_masks():
    ref = np.zeros((8, 8), bool); ref[1:3, 1:3] = True
    assert validate_masks(ref, ref)["dice"] == 1.0
    assert validate_masks(ref, ref)["iou"] == 1.0
    pred = np.zeros_like(ref); pred[5:7, 5:7] = True
    scores = validate_masks(pred, ref)
    assert scores["dice"] == scores["iou"] == 0.0


def test_partial_overlap_and_pixel_counts():
    pred = np.array([[1, 1, 0]], bool); ref = np.array([[0, 1, 1]], bool)
    scores = validate_masks(pred, ref)
    assert (scores["true_positive_pixels"], scores["false_positive_pixels"], scores["false_negative_pixels"]) == (1, 1, 1)
    assert scores["dice"] == pytest.approx(0.5)
    assert scores["iou"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("pred,ref,expected", [
    (np.zeros((4, 4), bool), np.zeros((4, 4), bool), (1, 1, 1, 1)),
    (np.zeros((4, 4), bool), np.ones((4, 4), bool), (0, 0, 0, 0)),
    (np.ones((4, 4), bool), np.zeros((4, 4), bool), (0, 0, 0, 0)),
])
def test_empty_denominator_conventions(pred, ref, expected):
    scores = validate_masks(pred, ref)
    assert (scores["dice"], scores["iou"], scores["pixel_precision"], scores["pixel_recall"]) == expected


def test_mismatched_dimensions_rejected():
    with pytest.raises(ValidationInputError, match="dimensions differ"):
        validate_masks(np.zeros((3, 4)), np.zeros((4, 3)))


def test_combined_mask_and_zip_preserve_instances():
    binary = np.zeros((12, 12), np.uint8); binary[1:3, 1:3] = 255; binary[7:10, 7:10] = 255
    mask, labels = load_binary_mask(png(binary > 0))
    assert mask.sum() == 13 and labels.max() == 2
    first = np.zeros_like(binary); first[1:3, 1:3] = 255
    second = np.zeros_like(binary); second[7:10, 7:10] = 255
    zip_mask, zip_labels = load_instance_masks_zip(zip_masks([("masks/a.png", png(first > 0)), ("masks/b.png", png(second > 0))]), binary.shape)
    assert zip_mask.sum() == 13 and np.unique(zip_labels[zip_labels > 0]).size == 2


def test_object_matching_is_one_to_one():
    ref = np.zeros((10, 16), bool); ref[2:7, 1:6] = True; ref[2:7, 10:15] = True
    pred = ref.copy()
    pred_labels = np.where(pred, 1, 0)  # one merged prediction overlaps both references
    ref_labels = np.zeros_like(ref, int); ref_labels[2:7, 1:6] = 1; ref_labels[2:7, 10:15] = 2
    scores = validate_masks(pred, ref, pred_labels, ref_labels)
    assert scores["matched_nuclei"] == 1
    assert scores["missed_nuclei"] == 1


def test_assignment_prioritizes_more_threshold_valid_matches():
    from services.validation import _hungarian_max
    weights = np.array([[1.9, 1.0], [1.0, 0.0]])
    rows, cols = _hungarian_max(weights)
    assert len(set(rows)) == len(set(cols)) == 2
    assert weights[rows, cols].sum() == pytest.approx(2.0)


@pytest.mark.parametrize("entries", [
    [("note.txt", b"not a mask")],
    [("mask.png", b"broken png")],
    [("../mask.png", png(np.ones((4, 4), bool)))],
])
def test_invalid_or_unsupported_zip_rejected(entries):
    with pytest.raises(ValidationInputError):
        load_instance_masks_zip(zip_masks(entries), (4, 4))


def test_zip_mask_dimensions_must_match():
    with pytest.raises(ValidationInputError, match="do not match"):
        load_instance_masks_zip(zip_masks([("one.png", png(np.ones((2, 2), bool)))]), (3, 3))


def test_overlapping_per_nucleus_masks_rejected():
    one = np.zeros((5, 5), bool); one[1:4, 1:3] = True
    two = np.zeros((5, 5), bool); two[1:4, 2:4] = True
    archive = zip_masks([("one.png", png(one)), ("two.png", png(two))])
    with pytest.raises(ValidationInputError, match="overlap"):
        load_instance_masks_zip(archive, (5, 5))
