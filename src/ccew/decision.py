"""Decision rule (section 4.4): three gates, three alert levels.

Gate 1, anomaly: combined z below -3 on two consecutive acquisitions.
Gate 2, localisation: the anomaly starts at one control point and is absent upstream.
Gate 3, climate stability: the basin's 30-day SPI stays above -1.
Gate 1 alone: Watch. Gates 1 and 2: Warning. All three: High-Probability Tactical
Closure Alert, with the first failed control point and the irrigated area downstream.
Anomalies inside a known operations window (maintenance) are downgraded to Watch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEVELS = ("None", "Watch", "Warning", "Alert")


@dataclass
class Decision:
    t: int
    level: str
    first_cp: int | None
    hectares_downstream: float = 0.0
    gates: tuple[bool, bool, bool] = (False, False, False)


def decide(z: np.ndarray, spi30: np.ndarray, *, z_alert: float = -3.0, z_normal: float = -1.5,
           spi_floor: float = -1.0, z_upstream: float = -3.0, ops_windows: np.ndarray | None = None,
           hectares_per_cp: np.ndarray | None = None) -> list[Decision]:
    """z: (dates, control points) ordered upstream to downstream; spi30: (dates,).

    Gate 2 ("the anomaly starts at one control point and is absent upstream of it") is read
    literally: every upstream point stays at or above ``z_upstream`` (default: the anomaly floor,
    -3) on both dates, and at least one upstream point exists as a reference. A stricter reading,
    ``z_upstream=-1.5`` (upstream inside the normal band), is evaluated in the README: it delays
    alerts because some upstream point dips below -1.5 by chance most of the time.
    """
    n_t, n_cp = z.shape
    ha = hectares_per_cp if hectares_per_cp is not None else np.zeros(n_cp)
    out = []
    for t in range(n_t):
        if t == 0:
            out.append(Decision(t, "None", None))
            continue
        hit = (z[t] < z_alert) & (z[t - 1] < z_alert)                         # gate 1, per control point
        g1 = bool(hit.any())
        first = int(np.argmax(hit)) if g1 else None
        g2 = bool(g1 and first > 0 and np.all(z[t, :first] >= z_upstream) and np.all(z[t - 1, :first] >= z_upstream))
        g3 = bool(spi30[t] > spi_floor)
        level = "Alert" if (g1 and g2 and g3) else "Warning" if (g1 and g2) else "Watch" if g1 else "None"
        if level != "None" and ops_windows is not None and ops_windows[t]:
            level = "Watch"
        out.append(Decision(t, level, first, float(ha[first:].sum()) if first is not None else 0.0, (g1, g2, g3)))
    return out


def detect_return(z: np.ndarray, z_alert: float = -3.0, z_normal: float = -1.5) -> list[int]:
    """Inverse detector, "water returns": a control point that was dry (z below the alert floor on
    the two previous acquisitions) is back to normal (z above -1.5) on two consecutive acquisitions."""
    hits = []
    for t in range(3, z.shape[0]):
        was_dry = (z[t - 3] < z_alert) & (z[t - 2] < z_alert)
        back = (z[t - 1] > z_normal) & (z[t] > z_normal)
        if (was_dry & back).any():
            hits.append(t)
    return hits
