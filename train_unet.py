"""Train/evaluate a reproducible U-Net on BBBC038 stage1_train directory layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from services.dataset import MicroscopyMaskDataset, discover_bbbc038
from services.unet import UNet, predict_mask, separate_instances
from services.validation import validate_masks
from services.image_loader import load_image
from services.preprocessing import preprocess
from services.classical_segmentation import segment_cells


def split_indices(length: int, seed: int = 42, ratios=(0.7, 0.15, 0.15)):
    if length < 3 or not np.isclose(sum(ratios), 1.0):
        raise ValueError("Need at least 3 images and split ratios summing to 1.")
    ids = list(range(length)); random.Random(seed).shuffle(ids)
    n_train, n_val = int(length*ratios[0]), int(length*ratios[1])
    n_train, n_val = max(1, n_train), max(1, n_val)
    if n_train + n_val >= length:
        n_train = length - 2
    return ids[:n_train], ids[n_train:n_train+n_val], ids[n_train+n_val:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="BBBC038 stage1_train directory")
    parser.add_argument("--output", default="models/unet_best.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--max-images", type=int, default=None,
                        help="Optional deterministic subset for a small compute budget.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch size, and patience must be positive.")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    records = discover_bbbc038(args.data)
    if args.max_images is not None:
        if args.max_images < 3: raise ValueError("--max-images must be at least 3.")
        selection = list(range(len(records))); random.Random(args.seed).shuffle(selection)
        records = [records[i] for i in selection[:args.max_images]]
    train_i, val_i, test_i = split_indices(len(records), args.seed)
    dataset = MicroscopyMaskDataset(records, args.size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = DataLoader(Subset(dataset, train_i), batch_size=args.batch_size, shuffle=True)
    val = DataLoader(Subset(dataset, val_i), batch_size=args.batch_size, shuffle=False)
    model = UNet().to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bce = nn.BCELoss(); history = {"train_loss": [], "validation_loss": []}
    best, waits = float("inf"), 0
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train(); train_loss = []
        for x, y, _ in train:
            x, y = x.to(device), y.to(device); optimizer.zero_grad(set_to_none=True)
            loss = bce(model(x), y); loss.backward(); optimizer.step(); train_loss.append(loss.item())
        model.eval(); val_loss = []
        with torch.inference_mode():
            for x, y, _ in val:
                val_loss.append(bce(model(x.to(device)), y.to(device)).item())
        tr, vl = float(np.mean(train_loss)), float(np.mean(val_loss))
        history["train_loss"].append(tr); history["validation_loss"].append(vl)
        print(f"epoch {epoch+1}: train={tr:.5f} validation={vl:.5f}")
        if vl < best:
            best, waits = vl, 0
            torch.save({"model_state_dict": model.state_dict(),
                        "config": {"architecture": "BioVisionUNet", "base_channels": 16,
                                   "input_size": args.size,
                                   "seed": args.seed, "epochs_requested": args.epochs,
                                   "batch_size": args.batch_size, "patience": args.patience,
                                   "max_images": args.max_images,
                                   "split_ids": {"train": [records[i][0] for i in train_i],
                                                 "validation": [records[i][0] for i in val_i],
                                                 "test": [records[i][0] for i in test_i]}}}, output)
        else:
            waits += 1
            if waits >= args.patience: break
    checkpoint = torch.load(output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    test_rows = []
    for record_index in test_i:
        image_id, image_path, mask_paths = records[record_index]
        image = load_image(image_path.read_bytes(), image_path.name)
        reference_labels = np.zeros((image.height, image.width), dtype=np.int32)
        for instance_id, mask_path in enumerate(mask_paths, start=1):
            from PIL import Image
            with Image.open(mask_path) as mask_image:
                if mask_image.format != "PNG" or mask_image.size != (image.width, image.height):
                    raise ValueError(f"{image_id}: mismatched reference mask {mask_path}")
                arr = np.asarray(mask_image)
            obj = np.any(arr[..., :3] != 0, axis=2) if arr.ndim == 3 else arr != 0
            if np.any((reference_labels > 0) & obj): raise ValueError(f"{image_id}: instance masks overlap")
            reference_labels[obj] = instance_id
        reference = reference_labels > 0
        probability, _ = predict_mask(model, image.display, 0.5, args.size, device)
        _, unet_labels = separate_instances(probability)
        unet_stats = validate_masks(unet_labels > 0, reference, unet_labels, reference_labels)
        classical_input = preprocess(image.display, ["Grayscale conversion", "Gaussian filter"])
        classical = segment_cells(classical_input)
        classical_stats = validate_masks(classical.labels > 0, reference, classical.labels, reference_labels)
        test_rows.append({"image_id": image_id, "unet": unet_stats, "classical": classical_stats})
    history_path = output.with_name("training_history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    config = checkpoint["config"] | {"epochs_completed": len(history["train_loss"]),
                                     "learning_rate": 1e-3, "optimizer": "AdamW",
                                     "loss": "binary_cross_entropy", "device_used": str(device)}
    config_path = output.with_name("training_config.json")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(history["train_loss"])+1), history["train_loss"], label="Training loss")
    ax.plot(range(1, len(history["validation_loss"])+1), history["validation_loss"], label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title="U-Net training history")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    plot_path = output.with_name("training_history.png")
    fig.savefig(plot_path, dpi=160); plt.close(fig)
    metrics_path = output.with_name("test_metrics.json")
    aggregate = {}
    for method in ("unet", "classical"):
        aggregate[method] = {key: float(np.mean([row[method][key] for row in test_rows]))
                             for key in ("dice", "iou", "pixel_precision", "pixel_recall",
                                         "object_precision", "object_recall", "object_f1")} if test_rows else {}
    metrics_path.write_text(json.dumps({"test_image_count": len(test_rows), "per_image": test_rows,
                                        "mean_metrics": aggregate}, indent=2), encoding="utf-8")
    print(f"saved best checkpoint: {output}; config: {config_path}; history: {history_path}; plot: {plot_path}; test metrics: {metrics_path}")


if __name__ == "__main__": main()
