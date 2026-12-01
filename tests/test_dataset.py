import numpy as np
import pytest
from PIL import Image

from services.dataset import discover_bbbc038
from services.validation import ValidationInputError


def make_item(root, image_id, image_shape=(12, 14), mask_shape=None):
    folder = root / image_id
    (folder / "images").mkdir(parents=True)
    (folder / "masks").mkdir()
    Image.fromarray(np.zeros(image_shape, dtype=np.uint8)).save(folder / "images" / f"{image_id}.png")
    shape = mask_shape or image_shape
    Image.fromarray(np.ones(shape, dtype=np.uint8) * 255).save(folder / "masks" / "nucleus.png")


def test_discover_validates_bbbc038_pairs_and_dimensions(tmp_path):
    make_item(tmp_path, "image-1")
    records = discover_bbbc038(tmp_path)
    assert len(records) == 1 and records[0][0] == "image-1"


def test_discover_rejects_mismatched_mask_dimensions(tmp_path):
    make_item(tmp_path, "image-1", mask_shape=(10, 10))
    with pytest.raises(ValidationInputError, match="match image dimensions"):
        discover_bbbc038(tmp_path)


def test_discover_rejects_unpaired_image_folder(tmp_path):
    (tmp_path / "missing-mask" / "images").mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(tmp_path / "missing-mask" / "images" / "missing-mask.png")
    with pytest.raises(ValidationInputError, match="at least one"):
        discover_bbbc038(tmp_path)
