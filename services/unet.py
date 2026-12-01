"""Compact binary U-Net and inference helpers for microscopy segmentation."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import cv2
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    """Four-level encoder/decoder U-Net returning foreground probabilities."""
    def __init__(self, base_channels: int = 16):
        super().__init__()
        b = base_channels
        self.enc1, self.enc2 = DoubleConv(1, b), DoubleConv(b, 2*b)
        self.enc3, self.enc4 = DoubleConv(2*b, 4*b), DoubleConv(4*b, 8*b)
        self.pool = nn.MaxPool2d(2)
        self.bridge = DoubleConv(8*b, 16*b)
        self.up4, self.dec4 = nn.ConvTranspose2d(16*b, 8*b, 2, 2), DoubleConv(16*b, 8*b)
        self.up3, self.dec3 = nn.ConvTranspose2d(8*b, 4*b, 2, 2), DoubleConv(8*b, 4*b)
        self.up2, self.dec2 = nn.ConvTranspose2d(4*b, 2*b, 2, 2), DoubleConv(4*b, 2*b)
        self.up1, self.dec1 = nn.ConvTranspose2d(2*b, b, 2, 2), DoubleConv(2*b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        x = self.bridge(self.pool(e4))
        x = self.dec4(torch.cat((self.up4(x), e4), dim=1))
        x = self.dec3(torch.cat((self.up3(x), e3), dim=1))
        x = self.dec2(torch.cat((self.up2(x), e2), dim=1))
        x = self.dec1(torch.cat((self.up1(x), e1), dim=1))
        return torch.sigmoid(self.out(x))


def preprocess_image(image: np.ndarray, size: int = 256) -> torch.Tensor:
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[..., 0]
        elif arr.shape[2] in (3, 4):
            arr = (0.299*arr[..., 0] + 0.587*arr[..., 1] + 0.114*arr[..., 2])
        else:
            raise ValueError("Color input must have 1, 3, or 4 channels.")
    if arr.ndim != 2 or size < 32 or size % 16:
        raise ValueError("Expected a 2D image and input size >=32 divisible by 16.")
    arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr-lo)/max(hi-lo, 1.0)
    tensor = torch.from_numpy(arr)[None, None]
    return F.interpolate(tensor, (size, size), mode="bilinear", align_corners=False)


def preprocess_mask(mask: np.ndarray, size: int = 256) -> torch.Tensor:
    """Convert a binary/grayscale/RGB mask to a binary tensor using nearest resizing."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[2] not in (1, 3, 4):
            raise ValueError("Mask must be grayscale, RGB, or RGBA.")
        arr = np.any(arr[..., :3] != 0, axis=2) if arr.shape[2] > 1 else arr[..., 0] != 0
    if arr.ndim != 2 or size < 32 or size % 16:
        raise ValueError("Expected a 2D mask and input size >=32 divisible by 16.")
    tensor = torch.from_numpy((arr != 0).astype(np.float32))[None, None]
    return F.interpolate(tensor, (size, size), mode="nearest")


def predict_mask(model: UNet, image: np.ndarray, threshold: float = 0.5,
                 input_size: int = 256, device: str | torch.device = "cpu") -> tuple[np.ndarray, np.ndarray]:
    if not 0 < threshold < 1:
        raise ValueError("Probability threshold must be between 0 and 1.")
    model = model.to(device).eval()
    height, width = np.asarray(image).shape[:2]
    with torch.inference_mode():
        probs = model(preprocess_image(image, input_size).to(device))[0, 0].cpu().numpy()
    probs = cv2.resize(probs, (width, height), interpolation=cv2.INTER_LINEAR)
    return probs, probs >= threshold


def separate_instances(probabilities: np.ndarray, threshold: float = 0.5,
                       min_distance: int = 5, min_area: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Threshold semantic probabilities, then split touching regions with distance watershed."""
    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.ndim != 2 or not 0 < threshold < 1 or min_distance < 1 or min_area < 1:
        raise ValueError("Expected a 2D probability map and valid threshold/separation parameters.")
    mask = probs >= threshold
    if min_area > 1:
        count, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        mask = np.isin(cc, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area])
    if not mask.any():
        return mask, np.zeros(mask.shape, dtype=np.int32)
    distance = ndi.distance_transform_edt(mask)
    peaks = peak_local_max(distance, labels=mask, min_distance=min_distance, exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for marker_id, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = marker_id
    if not markers.any():
        _, markers = cv2.connectedComponents(mask.astype(np.uint8), 8)
    labels = watershed(-distance, markers, mask=mask).astype(np.int32)
    return mask, labels


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[UNet, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained U-Net weights not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint.get("config", {})
    model = UNet(base_channels=int(config.get("base_channels", 16)))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), config
