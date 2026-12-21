"""Meteorological decoupling (section 4.3).

A gradient-boosted model learns the wetted width each control point should have
given weather and season. The residual is standardised per control point with
the model's own error on a held-out year:  z(i, t) = (observed - predicted) / sigma(i).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

FEATURES = ["rain7", "rain30", "rain90", "temp30", "pet30", "doy_sin", "doy_cos"]


def weather_features(rain: np.ndarray, temp: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Rolling weather features for each image day, from daily rain (mm) and temperature (°C)."""
    def trailing(x, w):
        c = np.concatenate([[0.0], np.cumsum(x)])
        return np.array([c[d + 1] - c[max(0, d + 1 - w)] for d in day])
    t30 = trailing(temp, 30) / 30
    pet = np.maximum(0, 0.16 * (t30 + 5) ** 1.5) * 30          # crude temperature-driven evaporation proxy
    doy = 2 * np.pi * (day % 365) / 365
    return np.column_stack([trailing(rain, 7), trailing(rain, 30), trailing(rain, 90), t30, pet,
                            np.sin(doy), np.cos(doy)])


class WidthBaseline:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.models: list[GradientBoostingRegressor] = []
        self.sigma: np.ndarray | None = None

    def fit(self, X: np.ndarray, widths: np.ndarray, holdout: np.ndarray) -> WidthBaseline:
        """X: (dates, features); widths: (dates, control points); holdout: boolean mask of dates."""
        self.models, sig = [], []
        for i in range(widths.shape[1]):
            m = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=self.seed)
            m.fit(X[~holdout], widths[~holdout, i])
            sig.append(np.std(widths[holdout, i] - m.predict(X[holdout])))
            self.models.append(m)
        self.sigma = np.maximum(np.array(sig), 1e-6)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([m.predict(X) for m in self.models])

    def z(self, X: np.ndarray, widths: np.ndarray) -> np.ndarray:
        return (widths - self.predict(X)) / self.sigma


def spi(rain: np.ndarray, day: np.ndarray, window: int = 30, ref: slice | None = None) -> np.ndarray:
    """Standardised Precipitation Index over a trailing window (gamma fit, Thom/McKee style)."""
    c = np.concatenate([[0.0], np.cumsum(rain)])
    totals_all = np.array([c[d + 1] - c[max(0, d + 1 - window)] for d in range(window - 1, len(rain))])
    ref_tot = totals_all[ref] if ref is not None else totals_all
    q = np.mean(ref_tot == 0)
    a, loc, scale = stats.gamma.fit(ref_tot[ref_tot > 0], floc=0)
    tot = np.array([c[d + 1] - c[max(0, d + 1 - window)] for d in day])
    p = q + (1 - q) * stats.gamma.cdf(tot, a, loc=loc, scale=scale)
    return stats.norm.ppf(np.clip(p, 1e-6, 1 - 1e-6))
