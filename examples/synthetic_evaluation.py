"""Score the decision rule on synthetic canals with known ground truth (paper, section 5.2 metrics).

These numbers test the method's logic under stated simulation assumptions. They
are not a validation on real imagery; section 5 of the paper describes that study.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from ccew.decision import detect_return
from ccew.pipeline import monitor
from ccew.simulate import YEAR, Scenario, simulate

CP_SPACING_KM = 2.0


def first(decs, level, after):
    return next((d for d in decs if d.level == level and d.t >= after), None)


def episodes(levels: list[str], level: str = "Alert") -> int:
    return sum(1 for i, x in enumerate(levels) if x == level and (i == 0 or levels[i - 1] != level))


def evaluate(n: int = 60, revisit: int = 3, seed: int = 1, closure_only: bool = False, z_upstream: float = -3.0) -> dict:
    rng = np.random.default_rng(seed)
    res = {"revisit_days": revisit, "runs": {}}
    lat_alert, lat_g1, loc_err, missed = [], [], [], 0
    for k in range(n):
        site, t0 = int(rng.integers(2, 12)), int(3 * YEAR + rng.integers(40, 300))
        m = monitor(z_upstream=z_upstream, run=simulate(Scenario("closure", t0, site), revisit=revisit, seed=1000 + k))
        idx0 = int(np.searchsorted(m.day, t0))
        a = first(m.decisions, "Alert", idx0)
        g = next((d for d in m.decisions[idx0:] if d.gates[0]), None)
        if a is None:
            missed += 1
        else:
            lat_alert.append(int(m.day[a.t] - t0))
            loc_err.append(abs(a.first_cp - site) * CP_SPACING_KM)
        if g is not None:
            lat_g1.append(int(m.day[g.t] - t0))
    q = lambda x: [float(np.percentile(x, p)) for p in (10, 50, 90)] if x else None  # noqa: E731
    res["closure"] = {"runs": n, "detected": n - missed, "alert_latency_days_p10_p50_p90": q(lat_alert),
                      "gate1_latency_days_p10_p50_p90": q(lat_g1),
                      "localisation_error_km_mean": float(np.mean(loc_err)) if loc_err else None,
                      "exact_site_share": float(np.mean(np.array(loc_err) == 0)) if loc_err else None}
    if closure_only:
        return res
    fa_alerts, reach_years = 0, 0
    for k in range(n):
        m = monitor(z_upstream=z_upstream, run=simulate(Scenario("normal"), revisit=revisit, seed=5000 + k))
        fa_alerts += episodes([d.level for d in m.decisions])
        reach_years += 15
    res["normal"] = {"runs": n, "alert_episodes": fa_alerts, "false_alarms_per_100_reach_years":
                     round(100 * fa_alerts / reach_years, 2)}
    kept_below, anomalies, drought_alerts = 0, 0, 0
    for k in range(n):
        t0 = int(3 * YEAR + rng.integers(100, 280))
        m = monitor(z_upstream=z_upstream, run=simulate(Scenario("drought", t0), revisit=revisit, seed=7000 + k))
        for d in m.decisions:
            if d.gates[0]:
                anomalies += 1
                kept_below += d.level != "Alert"
        drought_alerts += episodes([d.level for d in m.decisions])
    res["drought"] = {"runs": n, "anomalous_dates": anomalies, "kept_below_alert": kept_below,
                      "drought_rejection": round(kept_below / anomalies, 3) if anomalies else None,
                      "alert_episodes": drought_alerts}
    worst, maint = [], max(10, n // 3)
    for k in range(maint):
        t0 = int(3 * YEAR + rng.integers(40, 280))
        m = monitor(z_upstream=z_upstream, run=simulate(Scenario("maintenance", t0, 2, ops_window=(t0 - 2, t0 + 30)), revisit=revisit,
                             seed=9000 + k))
        lv = [d.level for d in m.decisions if m.day[d.t] < t0 + 30]
        worst.append(max(lv, key=["None", "Watch", "Warning", "Alert"].index))
    res["maintenance"] = {"runs": maint, "worst_level_inside_window": {lv: worst.count(lv) for lv in set(worst)}}
    lat_ret = []
    for k in range(maint):
        t0 = int(3 * YEAR + rng.integers(160, 300))
        m = monitor(z_upstream=z_upstream, run=simulate(Scenario("reopening", t0, 2), revisit=revisit, seed=11000 + k))
        hits = [t for t in detect_return(m.z) if m.day[t] >= t0]
        if hits:
            lat_ret.append(int(m.day[hits[0]] - t0))
    res["reopening"] = {"runs": maint, "detected": len(lat_ret), "latency_days_p10_p50_p90": q(lat_ret)}
    return res


if __name__ == "__main__":
    t = time.time()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    out = {"main": evaluate(n=n, revisit=3)}
    out["revisit_sweep"] = {}
    for r in (1, 2, 3, 5, 6):
        out["revisit_sweep"][r] = evaluate(n=max(15, n // 3), revisit=r, seed=r, closure_only=True)["closure"]
    out["strict_gate2_upstream_above_-1.5"] = evaluate(n=n, revisit=3, z_upstream=-1.5)
    out["seconds"] = round(time.time() - t, 1)
    print(json.dumps(out, indent=1))
