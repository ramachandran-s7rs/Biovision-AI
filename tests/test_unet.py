from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from services.unet import (UNet, load_checkpoint, predict_mask, preprocess_image,
                           preprocess_mask, separate_instances)
from train_unet import split_indices


def test_unet_output_shape_and_probability_range():
    model = UNet(base_channels=2)
    output = model(torch.rand(1, 1, 32, 32))
    assert output.shape == (1, 1, 32, 32)
    assert torch.all((output >= 0) & (output <= 1))


def test_image_preprocessing_grayscale_and_rgb():
    gray = preprocess_image(np.arange(64, dtype=np.uint8).reshape(8, 8), 32)
    rgb = preprocess_image(np.zeros((8, 8, 3), dtype=np.uint8), 32)
    assert gray.shape == rgb.shape == (1, 1, 32, 32)
    assert float(gray.min()) >= 0 and float(gray.max()) <= 1


def test_mask_preprocessing_uses_binary_nearest_resize():
    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    tensor = preprocess_mask(mask, 32)
    assert tensor.shape == (1, 1, 32, 32)
    assert set(torch.unique(tensor).tolist()) == {0.0, 1.0}


def test_invalid_preprocessing_and_threshold():
    with pytest.raises(ValueError): preprocess_image(np.zeros((8, 8)), 30)
    with pytest.raises(ValueError): predict_mask(UNet(2), np.zeros((32, 32)), 1.0, 32)


def test_inference_mask_shape_and_cpu():
    mask = np.zeros((33, 40), dtype=np.uint8); mask[8:25, 9:30] = 180
    probs, result = predict_mask(UNet(2), mask, 0.5, 32, "cpu")
    assert probs.shape == result.shape == mask.shape
    assert result.dtype == bool


def test_watershed_separates_touching_semantic_regions():
    probs = np.zeros((40, 60), dtype=np.float32)
    yy, xx = np.ogrid[:40, :60]
    first = (yy-20)**2 + (xx-22)**2 <= 10**2
    second = (yy-20)**2 + (xx-38)**2 <= 10**2
    probs[first | second] = 0.9
    _, instances = separate_instances(probs, threshold=0.5, min_distance=5, min_area=5)
    assert instances.max() == 2


def test_checkpoint_loading_and_missing_weights(tmp_path: Path):
    model = UNet(base_channels=2)
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": {"base_channels": 2, "input_size": 32}}, path)
    loaded, config = load_checkpoint(path)
    assert isinstance(loaded, UNet) and config["input_size"] == 32
    with pytest.raises(FileNotFoundError): load_checkpoint(tmp_path / "missing.pt")


def test_dataset_splits_are_reproducible_and_disjoint():
    first = split_indices(20, seed=7)
    assert first == split_indices(20, seed=7)
    assert not (set(first[0]) & set(first[1]) or set(first[0]) & set(first[2]) or set(first[1]) & set(first[2]))
    assert len(first[0]) + len(first[1]) + len(first[2]) == 20
