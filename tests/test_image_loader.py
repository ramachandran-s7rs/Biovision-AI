from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from services.image_loader import ImageValidationError, load_image


def encoded(array, fmt="PNG"):
    buf = BytesIO()
    Image.fromarray(array).save(buf, format=fmt)
    return buf.getvalue()


def test_load_png_metadata_and_pixels():
    pixels = np.arange(7 * 9, dtype=np.uint8).reshape(7, 9)
    data = load_image(encoded(pixels), "sample.png")
    assert (data.width, data.height, data.channels, data.image_format) == (9, 7, 1, "PNG")
    np.testing.assert_array_equal(data.pixels, pixels)


def test_load_rgb_image():
    pixels = np.zeros((4, 5, 3), dtype=np.uint8)
    data = load_image(encoded(pixels), "sample.png")
    assert data.channels == 3


@pytest.mark.parametrize("fmt, suffix", [("JPEG", ".jpg"), ("TIFF", ".tiff"), ("BMP", ".bmp")])
def test_supported_raster_formats(fmt, suffix):
    pixels = np.full((8, 9), 120, dtype=np.uint8)
    data = load_image(encoded(pixels, fmt), "sample" + suffix)
    assert data.image_format == fmt
    assert (data.width, data.height) == (9, 8)


def test_uint16_source_is_preserved_and_display_uses_image_range():
    pixels = np.array([[100, 1100], [600, 850]], dtype=np.uint16)
    data = load_image(encoded(pixels, "TIFF"), "sample.tiff")
    np.testing.assert_array_equal(data.pixels, pixels)
    assert data.display.min() == 0
    assert data.display.max() == 255


def test_invalid_and_wrong_extension_are_rejected():
    with pytest.raises(ImageValidationError):
        load_image(b"not an image", "broken.png")
    with pytest.raises(ImageValidationError):
        load_image(b"", "broken.exe")
