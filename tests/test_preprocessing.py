import numpy as np

from services.preprocessing import preprocess, to_grayscale


def test_grayscale_and_filters_preserve_shape_and_uint8():
    image = np.full((32, 32, 3), 120, dtype=np.uint8)
    image[8:24, 8:24] = 220
    gray = to_grayscale(image)
    result = preprocess(image, ["Gaussian filter", "Median filter", "CLAHE"],
                        gaussian_sigma=1.2, median_kernel=3)
    assert gray.shape == result.shape == (32, 32)
    assert result.dtype == np.uint8


def test_otsu_and_morphology_are_binary():
    image = np.zeros((30, 30), dtype=np.uint8)
    image[8:22, 8:22] = 255
    result = preprocess(image, ["Otsu threshold", "Morphological opening"])
    assert set(np.unique(result)).issubset({0, 255})
