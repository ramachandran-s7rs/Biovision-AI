"""Plain Markdown report generation for a reproducible analysis snapshot."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


def build_report(*, filename: str, image_info: dict, preprocessing: list[str],
                 segmentation: dict, measurements: pd.DataFrame, calibration: float | None = None) -> str:
    count = int(len(measurements))
    if count:
        mean_area = f"{measurements['Area (px^2)'].mean():.3f} px²"
        median_area = f"{measurements['Area (px^2)'].median():.3f} px²"
        mean_circ = f"{measurements['Circularity'].mean():.4f}"
    else:
        mean_area = median_area = mean_circ = "Not available (no objects detected)"
    prep = ", ".join(preprocessing) if preprocessing else "None"
    params = ", ".join(f"{key}: {value}" for key, value in segmentation.items())
    scale_note = f"Calibration: {calibration} µm/pixel" if calibration else "No physical calibration supplied; measurements are in pixels."
    return f"""# BioVision AI — Image Analysis Report

Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}

## Image information

- File: {filename}
- Dimensions: {image_info['width']} × {image_info['height']} px
- Channels: {image_info['channels']}
- Format: {image_info['format']}
- Source mode and data type: {image_info.get('mode', 'unknown')} / {image_info.get('dtype', 'unknown')}
- {scale_note}

## Methods

- Preprocessing: {prep}
- Segmentation: classical intensity thresholding, binary morphology, connected components, Euclidean distance transform, and marker-controlled watershed.
- Parameters: {params}

## Results

- Detected objects: {count}
- Mean object area: {mean_area}
- Median object area: {median_area}
- Mean circularity: {mean_circ}

## Limitations

This threshold-based workflow is sensitive to illumination, contrast, object overlap, staining, and parameter choices. It may merge, split, omit, or include structures that are not cells. Results are image-analysis measurements for review and are not diagnostic or biological conclusions. Inspect overlays and masks before interpretation. Physical units are meaningful only when the supplied pixel calibration is valid.
"""
