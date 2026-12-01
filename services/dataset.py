"""BBBC038 stage1_train folder reader with per-instance reference masks."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from services.image_loader import load_image
from services.validation import ValidationInputError, load_instance_masks_zip
from services.unet import preprocess_image, preprocess_mask
import torch
import torch.nn.functional as F


def discover_bbbc038(root: str | Path) -> list[tuple[str, Path, list[Path]]]:
    """Discover and validate Kaggle/BBBC038: ID/images/ID.png and ID/masks/*.png."""
    root = Path(root).resolve()
    records = []
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    for folder in folders:
        image = folder / "images" / f"{folder.name}.png"
        masks = sorted((folder / "masks").glob("*.png"))
        if not image.is_file() or not masks:
            raise ValidationInputError(f"{folder.name}: expected images/{folder.name}.png and at least one masks/*.png.")
        try:
            with Image.open(image) as im:
                if im.format != "PNG":
                    raise ValidationInputError(f"{folder.name}: source image must be PNG.")
                image_size = im.size
                im.verify()
            for mask_path in masks:
                with Image.open(mask_path) as im:
                    if im.format != "PNG" or im.size != image_size:
                        raise ValidationInputError(f"{folder.name}: mask {mask_path.name} must be PNG and match image dimensions {image_size}.")
                    im.verify()
        except (OSError, ValueError) as exc:
            if isinstance(exc, ValidationInputError):
                raise
            raise ValidationInputError(f"{folder.name}: invalid image or mask file: {exc}") from exc
        records.append((folder.name, image, masks))
    if not records:
        raise ValueError(f"No BBBC038 image folders found under {root}.")
    return records


class MicroscopyMaskDataset(Dataset):
    def __init__(self, records, input_size: int = 256):
        self.records, self.input_size = records, input_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_id, image_path, mask_paths = self.records[index]
        image_data = load_image(image_path.read_bytes(), image_path.name)
        arrays = []
        for path in mask_paths:
            with Image.open(path) as im:
                if im.format != "PNG" or im.size != (image_data.width, image_data.height):
                    raise ValidationInputError(f"{image_id}: mask {path.name} must be PNG and match source dimensions.")
                arr = np.asarray(im)
            foreground = np.any(arr[..., :3] != 0, axis=2) if arr.ndim == 3 else arr != 0
            arrays.append(foreground)
        reference = np.zeros((image_data.height, image_data.width), dtype=bool)
        for obj in arrays:
            if np.any(reference & obj):
                raise ValidationInputError(f"{image_id}: BBBC038 per-nucleus masks overlap.")
            reference |= obj
        image_tensor = preprocess_image(image_data.display, self.input_size)
        mask_tensor = preprocess_mask(reference, self.input_size)
        return image_tensor[0], mask_tensor[0], image_id
