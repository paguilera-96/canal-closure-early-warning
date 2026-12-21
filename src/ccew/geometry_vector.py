"""The paper's vector implementation (section 4.5), for GeoTIFF masks and Shapely centrelines.

Optional: `pip install -e ".[geo]"` (rasterio, shapely). Assumes the mask and the
centreline share a metric projection (UTM).
"""

from __future__ import annotations

import numpy as np


def water_polygon(mask_path: str):
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union

    with rasterio.open(mask_path) as src:
        mask = src.read(1).astype("uint8")
        polys = [shape(g) for g, v in shapes(mask, mask=mask == 1, transform=src.transform)]
    return unary_union(polys)


def transect(line, dist: float, half_width: float = 150.0):
    from shapely.geometry import LineString

    p, q = line.interpolate(dist), line.interpolate(dist + 1)
    dx, dy = q.x - p.x, q.y - p.y
    n = np.hypot(dx, dy)
    nx, ny = -dy / n * half_width, dx / n * half_width
    return LineString([(p.x - nx, p.y - ny), (p.x + nx, p.y + ny)])


def wetted_widths(centreline, water, spacing: float = 2000.0) -> list[float]:
    return [transect(centreline, d).intersection(water).length for d in np.arange(0, centreline.length, spacing)]
