"""Water masks from radar and optical imagery (spectral stream, section 4.2).

Radar: open water is a smooth reflector with low VV backscatter, separated
from land by an automatic Otsu threshold. Optical: NDWI and MNDWI are positive
over open water. Masks are cleaned with morphological opening and closing; a
closing canal breaks into isolated pools, so components per km rise.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return (green - nir) / np.maximum(green + nir, 1e-9)


def mndwi(green: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    return (green - swir1) / np.maximum(green + swir1, 1e-9)


def ndti(red: np.ndarray, green: np.ndarray) -> np.ndarray:
    """Normalised Difference Turbidity Index: rises as flow slows and sediment is exposed."""
    return (red - green) / np.maximum(red + green, 1e-9)


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Threshold that maximises the between-class variance of a bimodal histogram."""
    v = values[np.isfinite(values)].ravel()
    hist, edges = np.histogram(v, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[int(np.argmax(between))])


def radar_water_mask(vv_db: np.ndarray) -> np.ndarray:
    """Water where VV backscatter (dB) is below the Otsu threshold."""
    return vv_db < otsu_threshold(vv_db)


def optical_water_mask(green: np.ndarray, nir: np.ndarray, swir1: np.ndarray | None = None) -> np.ndarray:
    idx = mndwi(green, swir1) if swir1 is not None else ndwi(green, nir)
    return idx > 0


def clean(mask: np.ndarray, size: int = 3) -> np.ndarray:
    st = np.ones((size, size), bool)
    return ndimage.binary_closing(ndimage.binary_opening(mask, st), st)


def components_per_km(mask: np.ndarray, length_km: float) -> float:
    """Connected water bodies per km of canal; a healthy canal is one long body."""
    _, n = ndimage.label(mask)
    return n / max(length_km, 1e-9)


def thermal_contrast(lst: np.ndarray, water: np.ndarray, bank: np.ndarray) -> float:
    """Bank minus water land-surface temperature; shrinks as the channel dries."""
    return float(np.nanmean(lst[bank]) - np.nanmean(lst[water]))
