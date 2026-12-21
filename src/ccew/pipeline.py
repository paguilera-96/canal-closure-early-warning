"""End-to-end detector over one canal record: train on undisturbed years, monitor the last one."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseline import WidthBaseline, spi, weather_features
from .decision import Decision, decide
from .simulate import YEAR, Run


@dataclass
class Monitored:
    day: np.ndarray
    z: np.ndarray
    spi30: np.ndarray
    decisions: list[Decision]


def monitor(run: Run, train_years: int = 3, seed: int = 0, hectares_per_cp: np.ndarray | None = None,
            z_upstream: float = -3.0) -> Monitored:
    X = weather_features(run.rain, run.temp, run.day)
    train = run.day < train_years * YEAR
    holdout = train & (run.day >= (train_years - 1) * YEAR)          # last training year held out for sigma
    model = WidthBaseline(seed).fit(X[train], run.widths[train], holdout[train])
    live = ~train
    z = model.z(X[live], run.widths[live])
    s = spi(run.rain, run.day[live], ref=slice(0, train_years * YEAR - 30))
    ops = run.ops[live] if run.ops.size else None
    return Monitored(run.day[live], z, s, decide(z, s, z_upstream=z_upstream, ops_windows=ops, hectares_per_cp=hectares_per_cp))
