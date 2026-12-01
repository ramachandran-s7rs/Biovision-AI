"""Object level geometry and intensity measurements from labelled images."""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops

def measure_objects(labels: np.ndarray, original_image: np.ndarray,
                    micrometers_per_pixel: float | None = None) -> pd.DataFrame:
    """Measure regions in pixels, with optional physical units, and intensities on source data."""
    lab = np.asarray(labels, dtype=np.int32)
    if lab.ndim != 2:
        raise ValueError("Labels must be a 2D array.")
    source = np.asarray(original_image)
    if source.ndim == 2:
        intensity = source.astype(np.float64)
    elif source.ndim == 3 and source.shape[2] == 1:
        intensity = source[..., 0].astype(np.float64)
    elif source.ndim == 3 and source.shape[2] >= 3:
        # Keep native intensity scale (including uint16 microscopy) for measurements.
        rgb = source[..., :3].astype(np.float64)
        intensity = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    else:
        raise ValueError("Expected a grayscale or RGB image.")
    if intensity.shape != lab.shape:
        raise ValueError("Label and image dimensions must match.")
    rows = []
    scale = float(micrometers_per_pixel) if micrometers_per_pixel else None
    if scale is not None and scale <= 0:
        raise ValueError("Pixel calibration must be greater than zero.")
    for region in regionprops(lab, intensity_image=intensity):
        area = float(region.area)
        perimeter = float(region.perimeter)
        major, minor = float(region.axis_major_length), float(region.axis_minor_length)
        mean_intensity = float(region.intensity_mean)
        row = {
            "Object ID": int(region.label), "Area (px^2)": area, "Perimeter (px)": perimeter,
            "Equivalent diameter (px)": float(region.equivalent_diameter_area),
            "Major axis length (px)": major, "Minor axis length (px)": minor,
            "Aspect ratio": major / minor if minor > 0 else np.nan,
            "Circularity": 4.0 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else np.nan,
            "Solidity": float(region.solidity), "Centroid Y (px)": float(region.centroid[0]),
            "Centroid X (px)": float(region.centroid[1]), "Mean intensity": mean_intensity,
            "Integrated intensity": mean_intensity * area,
        }
        if scale is not None:
            row.update({"Area (µm^2)": area * scale ** 2,
                        "Perimeter (µm)": perimeter * scale,
                        "Equivalent diameter (µm)": float(region.equivalent_diameter_area) * scale,
                        "Major axis length (µm)": major * scale,
                        "Minor axis length (µm)": minor * scale,
                        "Centroid Y (µm)": float(region.centroid[0]) * scale,
                        "Centroid X (µm)": float(region.centroid[1]) * scale})
        rows.append(row)
    return pd.DataFrame(rows)


def summary_statistics(table: pd.DataFrame) -> dict[str, float | int | None]:
    if table.empty:
        return {"object_count": 0, "mean_area_px2": None, "median_area_px2": None,
                "mean_circularity": None}
    return {"object_count": int(len(table)), "mean_area_px2": float(table["Area (px^2)"].mean()),
            "median_area_px2": float(table["Area (px^2)"].median()),
            "mean_circularity": float(table["Circularity"].mean())}
