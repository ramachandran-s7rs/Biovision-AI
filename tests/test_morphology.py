import numpy as np
import pytest

from services.morphology import measure_objects, summary_statistics


def test_known_rectangle_geometry_intensity_and_calibration():
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[5:15, 8:18] = 1  # 10 x 10 pixels
    image = np.full((30, 30), 100, dtype=np.uint16)
    table = measure_objects(labels, image, micrometers_per_pixel=0.5)
    row = table.iloc[0]
    assert row["Area (px^2)"] == 100
    assert row["Mean intensity"] == 100
    assert row["Integrated intensity"] == 10000
    assert row["Area (µm^2)"] == 25
    assert row["Aspect ratio"] == pytest.approx(1.0)
    assert row["Circularity"] > 0
    assert 0 < row["Solidity"] <= 1


def test_empty_labels_and_summary():
    table = measure_objects(np.zeros((8, 8), dtype=np.int32), np.zeros((8, 8), dtype=np.uint8))
    assert table.empty
    assert summary_statistics(table)["object_count"] == 0


def test_invalid_calibration_rejected():
    with pytest.raises(ValueError):
        measure_objects(np.zeros((4, 4), dtype=int), np.zeros((4, 4)), -1)
