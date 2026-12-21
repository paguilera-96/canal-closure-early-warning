"""Geometric stream (section 4.1): wetted width at control points along a centreline.

Pure NumPy version on a raster water mask in a metric grid. `geometry_vector.py`
holds the paper's GeoPandas/Shapely version for vector masks.
"""

from __future__ import annotations

import numpy as np


def resample(centreline: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every `spacing` metres along a polyline (x, y in metres) and unit tangents."""
    seg = np.diff(centreline, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(seglen)])
    d = np.arange(0, cum[-1] + 1e-9, spacing)
    i = np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(seg) - 1)
    t = (d - cum[i]) / seglen[i]
    pts = centreline[i] + seg[i] * t[:, None]
    tang = seg[i] / seglen[i][:, None]
    return pts, tang


def wetted_widths(mask: np.ndarray, pixel_m: float, centreline: np.ndarray, spacing: float = 2000.0,
                  half_width: float = 150.0, step: float | None = None) -> np.ndarray:
    """Length (m) of each perpendicular transect that falls inside the water mask.

    `mask[row, col]` covers x = col * pixel_m, y = row * pixel_m (cell centres at +0.5).
    """
    step = step or pixel_m / 4
    pts, tang = resample(centreline, spacing)
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    offs = np.arange(-half_width, half_width + 1e-9, step)
    xy = pts[:, None, :] + offs[None, :, None] * normal[:, None, :]
    col = np.floor(xy[..., 0] / pixel_m).astype(int)
    row = np.floor(xy[..., 1] / pixel_m).astype(int)
    inside = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
    wet = np.zeros(inside.shape, bool)
    wet[inside] = mask[row[inside], col[inside]]
    return wet.sum(axis=1) * step
