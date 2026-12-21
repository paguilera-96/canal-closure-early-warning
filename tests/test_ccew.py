from __future__ import annotations

import numpy as np
import pytest

from ccew.baseline import spi
from ccew.decision import decide, detect_return
from ccew.geometry import wetted_widths
from ccew.pipeline import monitor
from ccew.simulate import YEAR, Scenario, simulate
from ccew.water import clean, components_per_km, ndwi, otsu_threshold, radar_water_mask


def test_ndwi_is_positive_over_water_and_negative_over_land():
    assert ndwi(np.array([0.08]), np.array([0.02]))[0] > 0      # water: green > NIR
    assert ndwi(np.array([0.08]), np.array([0.30]))[0] < 0      # vegetation: NIR > green


def test_otsu_separates_radar_water_from_land():
    rng = np.random.default_rng(0)
    vv = np.where(rng.random((100, 100)) < 0.3, rng.normal(-22, 1.5, (100, 100)), rng.normal(-9, 2, (100, 100)))
    thr = otsu_threshold(vv)
    assert -19 < thr < -12
    assert abs(radar_water_mask(vv).mean() - 0.3) < 0.02


def test_component_count_rises_when_canal_breaks_into_pools():
    healthy = np.zeros((20, 400), bool)
    healthy[8:12, :] = True
    pools = healthy.copy()
    pools[:, 50::60] = False
    pools[:, 51::60] = False
    pools[:, 52::60] = False
    assert components_per_km(clean(healthy), 4.0) < components_per_km(clean(pools), 4.0)


def test_wetted_width_matches_a_known_channel():
    pixel = 2.0                                  # metres
    mask = np.zeros((200, 2000), bool)
    mask[85:100, :] = True                       # rows 85..99 -> 30 m wide channel along x
    centre = np.array([[0.0, 185.0], [3990.0, 185.0]])
    w = wetted_widths(mask, pixel, centre, spacing=500)
    assert np.allclose(w, 30.0, atol=1.0)


def test_spi_is_close_to_standard_normal_on_its_reference():
    rng = np.random.default_rng(3)
    rain = np.where(rng.random(3000) < 0.3, rng.gamma(0.8, 8, 3000), 0.0)
    s = spi(rain, np.arange(29, 3000))
    assert abs(s.mean()) < 0.15 and 0.8 < s.std() < 1.2


def test_closure_is_alerted_and_localised():
    t0, site = 3 * YEAR + 150, 6
    m = monitor(simulate(Scenario("closure", t0, site), seed=3))
    i0 = int(np.searchsorted(m.day, t0))
    alert = next(d for d in m.decisions[i0:] if d.level == "Alert")
    assert alert.first_cp == site and m.day[alert.t] - t0 <= 10
    assert all(d.level != "Alert" for d in m.decisions[:i0])


def test_drought_is_not_alerted():
    m = monitor(simulate(Scenario("drought", 3 * YEAR + 200), seed=4))
    assert all(d.level != "Alert" for d in m.decisions)


def test_maintenance_inside_operations_window_stays_at_watch():
    t0 = 3 * YEAR + 120
    m = monitor(simulate(Scenario("maintenance", t0, 2, ops_window=(t0 - 2, t0 + 30)), seed=5))
    inside = [d.level for d in m.decisions if t0 <= m.day[d.t] < t0 + 30]
    assert "Watch" in inside and "Alert" not in inside and "Warning" not in inside


def test_reopening_is_detected_by_the_inverse_detector():
    t0 = 3 * YEAR + 250
    m = monitor(simulate(Scenario("reopening", t0, 2), seed=6))
    hits = [t for t in detect_return(m.z) if m.day[t] >= t0]
    assert hits and m.day[hits[0]] - t0 <= 12


def test_localisation_gate_needs_a_normal_upstream():
    z = np.zeros((3, 5))
    z[1:, :] = -5                              # everything fails at once: drought-like, no upstream reference
    spi30 = np.zeros(3)
    assert decide(z, spi30)[2].level == "Watch"
    z[1:, 0] = 0                               # upstream normal, step at control point 1
    assert decide(z, spi30)[2].level == "Alert"


def test_vector_widths_match_raster():
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import LineString, box

    from ccew.geometry_vector import wetted_widths as vw
    water = box(0, 170, 4000, 200)
    w = vw(LineString([(0, 185), (3990, 185)]), water, spacing=500)
    assert np.allclose(w, 30.0) and shapely
