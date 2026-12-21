# canal-closure-early-warning

Flag irrigation-canal closures that weather cannot explain, using open satellite imagery
(Sentinel-1 radar, Sentinel-2 / Landsat optical and thermal) and open weather data.

The method is the one described in my paper
*Detecting Non-Natural Water Closures: A Remote-Sensing
Early-Warning Framework for Irrigation Infrastructure in Conflict Zones* (North Crimean Canal case study): water masks → wetted width at control
points along the canal → a weather baseline per control point → standardised residuals
z(i, t) → a three-gate decision rule (Watch / Warning / High-Probability Tactical Closure
Alert), plus an inverse detector for "water returns".

> **About this repository.** Code written in 2026; results below are compared with the paper.
> The paper itself reports
> **no measured results on real imagery**: its figures are labelled synthetic, and section 5
> is a validation *design*. Accordingly, this repository (1) implements the method,
> (2) evaluates the decision logic on synthetic canals with known ground truth, using the
> paper's own section 5.2 metrics, and (3) checks the two quantitative claims the paper does
> make. **None of the numbers below come from real satellite data.** The real-imagery study
> of section 5 is still to be done.

## Run it

```bash
pip install -e ".[dev]"          # numpy, scipy, scikit-learn
pip install -e ".[dev,geo]"      # + rasterio / shapely / geopandas for the paper's vector code
pytest -q                         # 11 tests (1 needs [geo])
python examples/synthetic_evaluation.py 45 > results/synthetic_evaluation.json   # ~14 min, 2 cores
```

## What is in it

| Module | Paper | What it does |
|---|---|---|
| `water.py` | §4.2 | NDWI, MNDWI, NDTI, Otsu threshold, radar/optical water masks, fragmentation (components per km), thermal water–bank contrast |
| `geometry.py` | §4.1 | Wetted width along transects at control points (pure NumPy, on a raster mask) |
| `geometry_vector.py` | §4.5 | The paper's vector version (rasterio polygons, Shapely transects), optional `[geo]` extra |
| `baseline.py` | §4.3 | Weather features (rain 7/30/90 d, temperature, evaporation proxy, day-of-year harmonics), one gradient-boosted model per control point, σ(i) from a held-out year, 30-day SPI |
| `decision.py` | §4.4, §5.3 | The three gates, operations-calendar downgrade, inverse "water returns" detector |
| `simulate.py` | Figs. 3–4 | Synthetic canals: normal, drought, closure, maintenance in a known window, reopening |
| `pipeline.py` | — | Train 3 years, monitor year 4 |

### Decision rule as implemented

1. **Anomaly:** z < −3 at a control point on two consecutive acquisitions.
2. **Localisation:** at least one control point upstream of the first anomalous one, and none
   of them anomalous (z ≥ −3) on either date. *This is the literal reading of "absent upstream".*
   `z_upstream=-1.5` gives a stricter reading (upstream inside the normal band). Both are
   evaluated below.
3. **Climate stability:** 30-day SPI > −1.

Gate 1 → Watch; gates 1 + 2 → Warning; all three → Alert. Inside a known operations window,
anything above None is downgraded to Watch.

Not implemented: the "two different sensors within 72 hours" variant of gate 1, since the
simulator has one image stream, and reservoir altimetry as a baseline feature.

## Synthetic evaluation (`results/synthetic_evaluation.json`)

These are the simulator's assumptions, not facts about any canal:
- 16 control points, 38 m wide at the head narrowing to 22 m.
- 1.2 m width noise per image.
- The channel drains with a 1.5-day time constant, and the dry front travels 2 control points per day.
- One image every 3 days.
- 4 years of daily weather; train on years 1–3 (year 3 held out for σ), monitor year 4.
- 45 runs per scenario, with sites and dates drawn at random.

| Metric (paper §5.2) | Literal gate 2 (default) | Strict gate 2 (z_upstream = −1.5) |
|---|---|---|
| Closures detected | 45 / 45 | 45 / 45 |
| **Detection latency**, flow stop → Alert (p10 / p50 / p90) | **4 / 5 / 16 days** | 4 / 10 / 49 days |
| Gate 1 latency (p10 / p50 / p90) | 4 / 5 / 6 days | 4 / 5 / 6 days |
| **Localisation error** | 0 km (45/45 at the exact control point) | 0 km |
| **False alarms** per 100 reach-years (no event) | 0.74 (5 episodes in 675 reach-years) | **0** |
| **Drought rejection** (dry-period anomalies kept below Alert) | 82 % (23 / 28) | **100 %** (28 / 28) |
| Maintenance inside the operations window | 15 / 15 held at Watch | 15 / 15 held at Watch |
| Reopening detected ("water returns") | 15 / 15, 7 / 8 / 9 days | 15 / 15, 7 / 8 / 9 days |

Revisit sweep, closure latency in days (p10 / p50 / p90), literal gate 2, 15 runs each:

| Revisit | Gate 1 | Alert |
|---|---|---|
| 1 day | 2 / 2 / 2 | 2 / 2 / 4 |
| 2 days | 3 / 3 / 4 | 3 / 3 / 4 |
| 3 days | 4 / 5 / 6 | 4 / 6 / 19 |
| 5 days | 6 / 9 / 10 | 7 / 9 / 21 |
| 6 days | 7 / 10 / 12 | 7 / 11 / 28 |

## Checking the paper's claims

| Claim | Result | Verdict |
|---|---|---|
| §4.3: "with images every three days, [gate 1 is passed] about five days after flow stops" | median 5 days (p10–p90: 4–6) | ✓ holds |
| §5.4: "expected time from loss of flow to alert at roughly 3 to 10 days, plus the time the channel takes to drain" | literal gate 2: median 5, and 82 % (37 / 45) of closures within 10 days. Strict gate 2: median 10 days with a long tail | ✓ holds for the typical case. ✗ for the tail, which the paper does not mention |
| §4.4: the three gates separate closures from drought | Only partly. With the literal gate 2, 5 of 28 drought anomalies reached Alert: the SPI gate lags the onset of drought. With the strict gate 2, drought rejection is perfect, but alerts arrive later | **Trade-off not stated in the paper** |

**What the paper should add (§4.4 / §5.4).** Gate 2 has a threshold that matters. If
"absent upstream" means "no upstream anomaly" (z ≥ −3), alerts are fast but some droughts
get through. If it means "upstream inside the normal band" (z > −1.5), droughts are rejected,
but some upstream point dips below −1.5 by chance most of the time. With 10 upstream points
over 2 dates that probability is 1 − 0.933²⁰ ≈ 75 %, so alerts wait for a lucky pair of dates.
The paper already calls its thresholds "starting values, to be calibrated". These synthetic
results show which way the calibration trades latency against false alarms.

## Licence

MIT. Paper: Pablo Aguilera, *Detecting Non-Natural Water Closures: A Remote-Sensing Early-Warning
Framework for Irrigation Infrastructure in Conflict Zones*.
