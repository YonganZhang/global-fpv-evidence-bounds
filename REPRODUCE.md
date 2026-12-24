# Reproduction Guide

## Tier 1 | Offline smoke checks

From the repository root, install requirements in a fresh Python environment and run the suite.

```bash
python3 -m pip install -r requirements.txt
bash scripts/run_reproduction.sh
```

The suite verifies SHA-256 digests, runs 18 numerical smoke checks on 120 synthetic sites and runs the production aggregate checks. Output goes to results/. The synthetic sample exercises the physical equations only.

## Tier 2 | Offline evidence

```bash
python3 -m src.verify.reproduce_manuscript_headlines
python3 -m src.pipeline.fig5 --output results/fig5
python3 -m src.verify.site_population
```

The verifier reconstructs all contextual weights from frozen scores and runs the notebook calculations exported to src/verify/offline_capsule.py. It compares the ZIP with the directory, verifies 320 coalitions, 85 physical runs, 108 delivery settings and 24 disjoint Fisher tests. See results/manuscript_headline_verification.json for labels and results. The independent site_population command tests boundary cases unless supplied with a run directory and site reference.

The primary current reference gives 1,442 TWh/yr within 1,015–1,778 across settings, 26.4 km³/yr of avoided evaporation and 44/52 of 142 countries reaching 10% at the core endpoints. The five 2090 totals are 1,669, 1,930, 2,234, 2,718 and 3,018 TWh/yr. Static sites are retained. Local feeder availability is multiplied by elapsed years since 2020 divided by 70. Remote increments are already phased in transmission.csv. The unphased trajectories_models.csv supplies an independent 2090 comparison.

The 80% radius is a delivered-energy weighted quantile of remote sites, excluding local feeders and including the open tail. Individual site distances give 90.74 km. Interpolation from the capsule's binned totals gives 91.16 km. S11h uses direct population distance for eligibility and detour times the greater of grid and population distances for line costs and losses. Its line-specific columns instead cap this routed length proxy. The 27 joint settings vary station cost, loss and detour with capacity tiers. These are scenario assumptions.

Files under data/legacy_2016_raster and docs/legacy_assets preserve older outputs. Historical numerical commands are available separately.

```bash
python3 -m src.pipeline.legacy_fig5 --output results/legacy_fig5
python3 -m src.analysis.cross_sensitivity_d_economic
```

## Tier 3: Full Global Inventory Pipeline on Authorized Provider Datasets

Because third-party terms prohibit redistributing raw WDPA polygons, LandScan population rasters, proprietary GRanD dam attributes, and OSM geometry layers (see [`DATA_LICENSES.md`](DATA_LICENSES.md)), running the raw 199,976-row geospatial stages requires staging the upstream datasets locally under an environment-configured root directory `FPV_DATA_ROOT` (never hardcode machine-specific paths):

```bash
export FPV_DATA_ROOT="/path/to/authorized_upstream_inputs"
```

### Expected Upstream Input Table Schema under `$FPV_DATA_ROOT`
1. `$FPV_DATA_ROOT/inventory/waterbodies_199976.parquet`: Merged GeoDAR v1.1, GRanD v1.3, and HydroLAKES v1.0 attributes with precomputed constraint columns (`wb_id`, `wb_type`, `country_iso3`, `area_km2`, `lat_deg`, `ice_days`, `in_wdpa_i_iv`, `in_wdpa_any_or_ramsar`, `dryup_known`, `no_observed_dryup`, `min_to_median_area_ratio`, `depth_mean_m`, `gust50_ms`, `wind_downtime_share`, `road_dist_lower_km`, `road_dist_upper_km`, `grid_dist_lower_km`, `grid_dist_upper_km`, `has_hydropower`, `pop_center_dist_km`).
   - Supply raw LandScan distance in `pop_center_dist_km`. The kernel and CLI add a 0.95 km cell and boundary-sampling allowance once to the nominal population threshold (10.95 or 20.95 km effective). For previously adjusted distances use `--pop-allowance-km 0` or `pop_allowance_km=0`. The archived present-day run accepts the boolean `ice_area_pass` in place of `ice_days` and the precomputed `specific_yield_kwh_kwp`. The evaporation cohort uses 12 months per measured water body, with `wb_id`, `month` and `lat_deg` in addition to the climate fields below.
   - **4-SSP future cost & WACC mapping note:** In the 2020s–2090 ensemble (`data/aggregates/country_cost_trajectories_wacc_learning.csv`; Supplementary Methods 6), `SSP1-2.6` and `SSP5-8.5` use their respective IMAGE capital-cost and Calcaterra et al. national WACC trajectories, `SSP2-4.5` uses the `SSP5-8.5` cost trajectory, and `SSP3-7.0` retains present-day national WACC.
2. `$FPV_DATA_ROOT/climate/monthly_climatology_199976x12.parquet`: ERA5 evaporation climatology for 176,478 sites with twelve valid months per site. Use monthly `ghi_wm2`, `temp_c`, `wind_speed_ms`, `koppen_main`, `lat_deg` and `pressure_pa`. The production solar yield is supplied separately in the inventory. The Jin calculation uses a fixed psychrometric constant.

### Executing the Full Parameterized Pipeline (`src/pipeline/`)

```bash
# 1. Full three-level + L2.5 hierarchy, stepwise ledger, and Penman water-saving evaluation
python3 -m src.pipeline.cli_full_pipeline \
  --data-root "${FPV_DATA_ROOT}" \
  --llm-dir data/llm_scores \
  --wacc-csv data/aggregates/country_cost_trajectories_wacc_learning.csv \
  --out-dir outputs/full_run

# 2. Continuous full-distance road + transmission connection-cost LCOE test (Extended Data Table 2)
python3 -m src.pipeline.continuous_connection_lcoe \
  --inventory "${FPV_DATA_ROOT}/inventory/waterbodies_199976.parquet" \
  --evaluated outputs/full_run/evaluated_core_lower.parquet \
  --out-csv outputs/full_run/continuous_lcoe_sensitivity.csv

# 3. Exact order-independent Shapley attribution & Lorenz/Gini concentration (Figs. 2c, 3d-e)
python3 -m src.pipeline.shapley_and_inequality \
  --evaluated outputs/full_run/evaluated_core_lower.parquet \
  --out-dir outputs/full_run/attribution_and_gini

# 4. Operating inland-water FPV host enrichment test (Extended Data Table 2)
python3 -m src.pipeline.operating_site_enrichment \
  --enrichment-csv data/aggregates/operating_fpv_enrichment.csv \
  --out-json outputs/full_run/operating_fpv_fisher_audit.json
```

### Primary distance convention

For both road columns supply the same GRIP4 all-class vector distance. For the grid upper-distance column use the GMWID 2026 line distance and for the lower-distance column subtract 2.5 km with a floor at zero. The lower energy endpoint uses upper distances. Hydropower credit is applied separately. Supply the archived ice_area_pass Boolean mask and specific_yield_kwh_kwp for exact parity with prepared site inputs. A raw climate rebuild is distinct from the offline aggregate tests.

The upstream hierarchy requires prepared, authorized site inputs. Raw infrastructure layers, climate rasters and the full future site panel are outside this repository. Use the delivery aggregates for offline verification. The S11h sensitivity and the additional score tables extend the primary benchmark.

### Additional site-level sensitivities

With the prepared v117 inventory, current partitions, population distances and both network distance archives in one input root, the following commands rebuild the score sensitivities, paired agreement and continuous connection costing. The final command uses a separate prepared 2090 delivery archive containing site_index.csv, trajectories_models.csv and the site partitions in sites/.

```bash
python3 -m src.analysis.primary_sensitivity --inputs "$FPV_ARCHIVE" --out results/site_checks
python3 -m src.pipeline.connection_cost_20km_repro_20261224 --outputs "$FPV_ARCHIVE" --out results/connection
python3 -m src.analysis.capacity_delivery --inputs "$FPV_DELIVERY" --out results/delivery
```

S11h uses transmission costs of 0.25, 0.45 and 0.80 million USD per routed km below 50 MW, from 50 through 300 MW and above 300 MW. Station charges are 0.08, 0.115 or 0.15 million USD per MW, losses are 0.5%, 0.75% or 1% per 100 km, and routing multipliers are 1.20, 1.25 or 1.30. Incremental energy is net of losses. The reference case retains existing local supply. The strict case applies the delivery budget to every site.

The agreement tables use single-measure absolute agreement ICC(A,1) and interval Krippendorff alpha on complete pairs. The 471 entities yield 489 field rows because each of 18 countries has two scores. Only 44 of 232 provinces have two numeric values. Separate national-field estimates appear in national_icc_detail.csv.
