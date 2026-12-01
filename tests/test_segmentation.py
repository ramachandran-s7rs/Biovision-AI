import numpy as np

from services.classical_segmentation import segment_cells


def two_disks():
    yy, xx = np.ogrid[:100, :120]
    image = np.full((100, 120), 240, dtype=np.uint8)
    image[(yy - 35) ** 2 + (xx - 35) ** 2 <= 12 ** 2] = 30
    image[(yy - 65) ** 2 + (xx - 85) ** 2 <= 15 ** 2] = 30
    return image


def test_connected_components_detect_known_disks():
    result = segment_cells(two_disks(), min_area=50, opening_radius=0, closing_radius=0,
                           use_watershed=False)
    assert result.object_count == 2
    assert int(result.binary_mask.sum()) > 1000


def test_watershed_and_labels_have_consistent_mask():
    result = segment_cells(two_disks(), min_area=50, opening_radius=0, closing_radius=0,
                           peak_distance=6, use_watershed=True)
    assert result.object_count >= 2
    assert np.all(result.labels[~result.binary_mask] == 0)


def test_empty_and_no_object_images_return_zero_objects():
    empty = segment_cells(np.zeros((32, 32), dtype=np.uint8), min_area=1)
    bright = segment_cells(np.full((32, 32), 255, dtype=np.uint8), min_area=1)
    assert empty.object_count == bright.object_count == 0
    assert not empty.binary_mask.any()
