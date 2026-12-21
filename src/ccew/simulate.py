"""Synthetic canal scenarios with known ground truth (the paper's figures 3 and 4 are of this kind).

A lined canal with `n_cp` control points. Daily weather drives a smooth wetted
width; satellites see it every `revisit` days with measurement noise. Scenarios:
normal, drought, tactical closure at a control point, maintenance shut-down at
the head inside a known operations window, and reopening after a closure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

YEAR = 365


@dataclass
class Scenario:
    kind: str = "normal"            # normal | drought | closure | maintenance | reopening
    event_day: int | None = None    # day flow stops (closure, maintenance) or returns (reopening)
    site: int | None = None         # first control point affected
    ops_window: tuple[int, int] | None = None


@dataclass
class Run:
    day: np.ndarray                 # image days
    rain: np.ndarray                # daily rain, full record
    temp: np.ndarray
    widths: np.ndarray              # (image days, control points), observed
    scenario: Scenario
    ops: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))


def weather(days: int, rng: np.random.Generator, drought: tuple[int, int] | None = None):
    doy = 2 * np.pi * np.arange(days) / YEAR
    wet_prob = 0.25 + 0.15 * np.cos(doy)                        # wetter winters
    rain = np.where(rng.random(days) < wet_prob, rng.gamma(0.8, 8.0, days), 0.0)
    if drought:
        a, b = drought
        rain[a:b] *= 0.05
    temp = 12 - 11 * np.cos(doy) + rng.normal(0, 2.5, days)
    return rain, temp


def natural_width(rain, temp, n_cp: int, base: np.ndarray, rng) -> np.ndarray:
    """Daily wetted width per control point: season and 30/90-day rain, plus slow wander."""
    c = np.concatenate([[0], np.cumsum(rain)])
    d = np.arange(len(rain))
    r30 = c[d + 1] - c[np.maximum(0, d + 1 - 30)]
    r90 = c[d + 1] - c[np.maximum(0, d + 1 - 90)]
    doy = 2 * np.pi * d / YEAR
    level = 0.85 + 0.10 * np.cos(doy - 0.5) + 0.12 * np.tanh((r30 - 45) / 40) + 0.08 * np.tanh((r90 - 135) / 90)
    level = np.clip(level, 0.3, 1.3)
    wander = np.cumsum(rng.normal(0, 0.004, len(rain)))
    wander -= np.convolve(wander, np.ones(60) / 60, mode="same")
    return base[None, :] * (level + wander)[:, None]


def simulate(sc: Scenario, *, n_cp: int = 16, years: int = 4, revisit: int = 3, noise_m: float = 1.2,
             drain_days: float = 1.5, front_cp_per_day: float = 2.0, seed: int = 0) -> Run:
    rng = np.random.default_rng(seed)
    days = years * YEAR
    drought = None
    if sc.kind == "drought":
        drought = (sc.event_day - 75, sc.event_day + 60)
    rain, temp = weather(days, rng, drought)
    base = np.linspace(38, 22, n_cp)                           # narrower downstream
    w = natural_width(rain, temp, n_cp, base, rng)
    floor = 0.6
    if sc.kind in ("closure", "maintenance", "reopening"):
        t0, k = sc.event_day, sc.site or 0
        for i in range(k, n_cp):
            delay = (i - k) / front_cp_per_day                 # dry front travels downstream
            tt = np.arange(days) - t0 - delay
            f = np.where(tt > 0, np.exp(-np.clip(tt, 0, None) / drain_days), 1.0)
            if sc.kind == "reopening":                         # closed for 120 days, flowing again after t0
                closed = (np.arange(days) >= t0 - 120) & (tt <= 0)
                f = np.where(closed, 0.0, np.where(tt > 0, 1 - np.exp(-np.clip(tt, 0, None) / drain_days) * (tt < 30), 1.0))
            if sc.kind == "maintenance" and sc.ops_window:
                f = np.where(np.arange(days) >= sc.ops_window[1], 1.0, f)
            w[:, i] = floor + (w[:, i] - floor) * f
    start = rng.integers(0, revisit)
    day = np.arange(start, days, revisit)
    obs = np.maximum(0, w[day] + rng.normal(0, noise_m, (len(day), n_cp)))
    ops = np.zeros(len(day), bool)
    if sc.ops_window:
        ops = (day >= sc.ops_window[0]) & (day < sc.ops_window[1])
    return Run(day, rain, temp, obs, sc, ops)
