# Reproduction Guide (`REPRODUCE.md`)

This repository supports **three distinct tiers of scientific reproducibility**, separating instant offline verification of physical-economic equations and manuscript statistics from full geospatial preprocessing over separately licensed third-party rasters.

---

## System & Software Requirements

- **Operating System**: Linux, macOS, or Windows (WSL2 recommended)
- **Hardware**: Any modern x86_64 or ARM64 CPU (`>= 2` cores, `>= 4 GB` RAM for Tiers 1–2; `>= 32 GB` RAM recommended for Tier 3 global raster/partition runs). **No GPU is required.**
- **Python**: Python `3.10`, `3.11`, or `3.12`
- **Packages**: Listed in [`requirements.txt`](requirements.txt) (`numpy`, `pandas`, `scipy`, `pyarrow`, `matplotlib`)

Install dependencies into a clean virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

---

## Tier 1: Offline CPU Physical-Economic & Evaporation Smoke Test (~3 Seconds)

Executes the complete mathematical engine (`src/core/`) end-to-end on a self-contained 120-waterbody multi-archetype benchmark sample (`data/smoke_sample/`) covering boreal lakes, connected mid-latitude reservoirs, access-locked waters, conservation/drying basins, deep/high-wind sites, and high-WACC regions:

```bash
python3 -m src.verify.run_smoke_test \
  --data-dir data \
  --results-dir results
```

### Verified Invariants (18 Checks)
1. Plane-of-array solar transposition (`Erbs` diffuse decomposition + `min(|lat|, 20°)` tilt) and Dörenkämper (2021) floating PV thermal cooling efficiency gain relative to land-mounted reference.
2. Prescribed footprint ceiling `min(c_t * A_i, 30 km^2)` (`30%` reservoirs, `10%` natural lakes) and `0.10 kW m^-2` capacity density.
3. Strict site-level monotonicity `0 <= G_{L3,i} <= G_{L2.5,i} <= G_{L2,i} <= G_{L1,i}` across all 120 water bodies, endpoint dominance (`upper >= lower`), and protection nesting (`conservative <= core`).
4. Machine-precision closure (`<= 1e-9 GWh`) of the 14-factor stepwise potential-reduction ledger (`L1 -> L2` and `L2 -> L3`).
5. Machine-precision additivity (`<= 1e-8 GWh`) of exact order-independent Shapley attributions (`2^5` environmental coalitions and `2^8` techno-economic coalitions).
6. Exact algebraic agreement (`<= 1e-12 USD MWh^-1`) of the discounted WACC + degradation LCOE solver and boundedness of continuous full-distance road/grid CapEx LCOE.
7. Monotonicity of Penman-adapted annual evaporation savings (`0 <= W_{L3} <= W_{L2} <= W_{L1}`), Lorenz/Gini concentration shift (`Gini(L3) > Gini(L1)`), lake-to-reservoir share reversal, and `0.1x-10x` multi-rate network expansion with exact two-player road/grid Shapley partitioning.

---

## Tier 2: Offline Reconstruction of 199,976 Water-Body Weights & All 51 Manuscript Benchmarks (~4 Seconds)

Rebuilds all **199,976** water-body contextual weights (`w_e`, `w_d`, `m`) from the frozen LLM score tables and internal-ID mapping (`0` external API calls), verifies the **471** cross-model audit pairs, and reproduces **51** quantitative benchmarks spanning the Abstract, Results (Figs. 1–5), Extended Data Tables 1–4, and core Supplementary Table S11/S12 highlights:

```bash
python3 -m src.verify.reproduce_manuscript_headlines \
  --data-dir data \
  --results-dir results
```

### Key Benchmarks Reproduced Offline
- **Global Hierarchy (Abstract, Fig. 1, Extended Data Table 1)**: `L1 = 16,735.03 TWh yr^-1`; `L2 = 3,985.60 TWh yr^-1` core lower (`2,838.14–4,561.28 TWh yr^-1`, `17.0–27.3%` of L1); `L2.5 = 2,586.89 TWh yr^-1`; `L3 = 658.07 TWh yr^-1` core lower (`444.89–1,495.30 TWh yr^-1`, `2.7–8.9%` of L1).
- **Reduction Mechanisms & Near-Shore Unlocking (Figs. 2–3)**: Ice cover removes `34.2%` of L1; missing road access removes `53.1%` of L2 versus `2.9%` for generation cost; access locks `1,928.82 TWh yr^-1` (`74.6%` of L2.5); `20 km` extensions unlock `+746.33 TWh yr^-1`.
- **Host Reversal (Fig. 4, Extended Data Table 2)**: Lakes drop from `11,391.09` (L1) to `164.73 TWh yr^-1` (L3), whereas reservoirs retain `493.33` of `5,343.94 TWh yr^-1` (`75.0%` of lower L3).
- **2090 Ensemble & Network Expansion (Fig. 5, Table S11d)**: `288` late-century trajectories across 4 SSPs and 3 CMIP6 models; `1,260` multi-rate (`0.1x–10x`) expansion runs reproducing exact anchored 2090 gains (`228.4`, `368.1`, `401.5`, `516.4 TWh yr^-1` at `1x`, `2.5x`, `3x`, `10x`) and confirming that `3x` pace captures `77.7%` of `10x` unlocked gains under the reference proximity-scaling model (`71–78%` at `2.5–3x`).
- **Robustness & Empirical Plant Validation (Extended Data Table 2)**: LLM weight ablation `alpha in {0, 0.25, 0.5, 0.75}` (`1,130.50`, `879.87`, `658.07`, `469.00 TWh yr^-1`); 2026 GMWID (`769.19 TWh yr^-1`) and GridGrapher (`759.76 TWh yr^-1`) transmission snapshots; independent `scipy.stats.fisher_exact` verification of 18 polygon-verified operating FPV sites (`16/18` reservoirs, `p = 2.59e-14`; `16/18` within `20 km` road & `25 km` grid, `p = 1.70e-8`).
- **Evaporation & Demand Co-Benefits (Extended Data Table 4)**: `218.94`, `65.28`, and `11.54 km^3 yr^-1` avoided evaporation across `L1`, `L2`, and `L3`; `119 -> 94 -> 14` countries meeting `>= 10%` of national final electricity demand (`25,090.07 TWh yr^-1` across 142 matched countries).

Or execute Tiers 1, 2, and SHA-256 verification together in one command:

```bash
bash scripts/run_reproduction.sh
```

---

## Tier 3: Full Global Inventory Pipeline on Authorized Provider Datasets

Because third-party terms prohibit redistributing raw WDPA polygons, LandScan population rasters, proprietary GRanD dam attributes, and OSM geometry layers (see [`DATA_LICENSES.md`](DATA_LICENSES.md)), running the raw 199,976-row geospatial stages requires staging the upstream datasets locally under an environment-configured root directory `FPV_DATA_ROOT` (never hardcode machine-specific paths):

```bash
export FPV_DATA_ROOT="/path/to/authorized_upstream_inputs"
```

### Expected Upstream Input Table Schema under `$FPV_DATA_ROOT`
1. `$FPV_DATA_ROOT/inventory/waterbodies_199976.parquet`: Merged GeoDAR v1.1, GRanD v1.3, and HydroLAKES v1.0 attributes with precomputed constraint columns (`wb_id`, `wb_type`, `country_iso3`, `area_km2`, `lat_deg`, `ice_days`, `in_wdpa_i_iv`, `in_wdpa_any_or_ramsar`, `dryup_known`, `no_observed_dryup`, `min_to_median_area_ratio`, `depth_mean_m`, `gust50_ms`, `wind_downtime_share`, `road_dist_lower_km`, `road_dist_upper_km`, `grid_dist_lower_km`, `grid_dist_upper_km`, `has_hydropower`, `pop_center_dist_km`).
   - **LandScan `0.95 km` resolution and boundary-sampling tolerance note:** In the global GIS preprocessing stage (`src/rebuild/rebuild_population_centers.py`), spherical distances from LandScan 30-arcsecond population-centre cells to densified water-body polygon boundaries are evaluated with a combined `+0.95 km` half-cell and boundary-sampling tolerance (`DISTANCE_THRESHOLD_KM = 10.95` for the nominal 10 km settlement threshold, or equivalently pre-adjusting `pop_center_dist_km = max(0, raw_pop_dist - 0.95)`). In the packaged kernel, `src/core/fpv_hierarchy_kernel.py` defaults to `POPULATION_MAX_KM = 10.0` (accepting `pop_threshold_km` in Python API calls) and `src/pipeline/cli_full_pipeline.py` expects pre-adjusted `pop_center_dist_km` inputs.
   - **4-SSP future cost & WACC mapping note:** In the 2020s–2090 ensemble (`data/aggregates/country_cost_trajectories_wacc_learning.csv`; Supplementary Methods 6), `SSP1-2.6` and `SSP5-8.5` use their respective IMAGE capital-cost and Calcaterra et al. national WACC trajectories, `SSP2-4.5` uses the `SSP5-8.5` cost trajectory, and `SSP3-7.0` retains present-day national WACC.
2. `$FPV_DATA_ROOT/climate/monthly_climatology_199976x12.parquet`: NASA POWER 2019–2023 (and CMIP6/TerraClimate scenario windows) monthly `ghi_wm2`, `temp_c`, `wind_speed_ms`, and `koppen_main`.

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

---

## Provenance Index for Supplementary Tables S11 and S12

This index separates three reproducibility scopes for Supplementary Tables S11 and S12:
1. **Recomputed & asserted automatically by `reproduce_manuscript_headlines` (51/51 checks):** Global L1/L2/L2.5/L3 bounds, stepwise ledger, `20 km` baseline unlocking (`+746.33 TWh yr^-1`), lake-to-reservoir shares, 288-trajectory 2090 ensemble, 1,260-row multi-rate Fig. 5e / Table S11d reference anchored gains (`1x`, `2.5x`, `3x`, `10x` and `77.7%` ratio), LLM `alpha` ablations, 2026 GMWID (`769.19`) and GridGrapher (`759.76 TWh yr^-1`) lower L3 snapshots, and independent `scipy.stats.fisher_exact` checks on the 18 strictly polygon-verified operating FPV sites (Table S12: `16/18` reservoirs `p = 2.59e-14`; `16/18` within `20 km` road & `25 km` grid `p = 1.70e-8`).
2. **Archived directly in license-clean CSV/JSON tables for direct offline inspection (zero downloads):** Full Table S11a CAPEX/O&M/WACC cross-sweeps (`data/aggregates/cross_sensitivity_d_economic.csv`, `data/aggregates/table_s11_structural_sensitivities.csv`), Table S11b A/B/C/D/D14/D-H 2×2 matrix & gap decomposition (`data/aggregates/matrix_2x2_comparison.csv`), Table S11c national Shapley shifts (`data/aggregates/matrix_2x2_country_shapley.csv`), Table S11d cross-rule 2090 scaling (`data/aggregates/cross_sensitivity_d_economic.csv`), Table S11e equivalent land & gross CO2/CO2eq benchmarks (`data/aggregates/ablations_and_cobenefits.csv`), and Table S12 per-site records & strictly L2-conditioned Fisher tests (`data/aggregates/table_s12_operating_hosts_verified.csv`, `data/aggregates/table_s12_strict_l2_fisher_summary.json`).
3. **Full Tier-3 rebuild from upstream geographic inputs:** Re-running raw polygon matching, GRIP4 vector road distance extraction (259.7M segments), 2026 GMWID/GridGrapher line extraction, and full 199,976-row waterbody partition sweeps (`src/analysis/cross_sensitivity_d_economic.py`) requires staging the separately licensed upstream geospatial datasets under `$FPV_DATA_ROOT`.

> **Note on `src/analysis/cross_sensitivity_d_economic.py`:** `src/analysis/cross_sensitivity_d_economic.py` is archived here as an **upstream reference script** documenting how the full-inventory sensitivity aggregates were computed over the local 199,976-waterbody partitions, GRIP4 vector-road/2026 GMWID parquet caches, and internal helper modules outside this packaged aggregate repository. It is **not** intended for standalone offline execution without those upstream caches. **Self-contained offline verification** of all packaged manuscript headlines, Table S11/S12 sensitivity aggregates, and file integrity runs directly via `python3 -B -m src.verify.reproduce_manuscript_headlines --data-dir data --results-dir <out>` (**51/51 PASS**) and `python3 -B -m src.verify.verify_checksums` (**97/97 PASS**).

| Table / Panel | Packaged Aggregate Inputs (Offline Verification) | Upstream Full-Inventory Source & Reference Script | Output Artifact & Scope |
| :--- | :--- | :--- | :--- |
| **Table S11a (Baseline A & Upgraded D economic sweeps)** | `data/aggregates/table_s11_structural_sensitivities.csv`, `data/aggregates/cross_sensitivity_d_economic.csv`, `data/aggregates/cross_sensitivity_d_economic.json`, `data/aggregates/ablations_and_cobenefits.csv` | Upstream reference script `src/analysis/cross_sensitivity_d_economic.py` (requires full local 199,976-site waterbody partitions, GRIP4 vector-road & 2026 GMWID parquet caches, and internal helper modules) | Exact L3, 8-factor Shapley `access/cost` and `roads+grids/cost` ratios across CAPEX (`600–1,500 USD/kW`), O&M (`1%, 2%, 3%`), WACC (`4%, 8%, 12%`) and financing-score removal |
| **Table S11b (Hydropower removal, 2026 grids, gap decomp, 2×2 matrix, 20 km single-factor)** | `data/aggregates/matrix_2x2_comparison.csv`, `data/aggregates/grid_2026_snapshot_comparison.csv`, `data/aggregates/cross_sensitivity_d_economic.csv`, `data/aggregates/table_s11_structural_sensitivities.csv` | Upstream reference script `src/analysis/cross_sensitivity_d_economic.py` + local GRIP4 vector (259.7M segments) & GMWID/GridGrapher parquet caches | A/B/C/D/D14/D-H totals, lower-to-upper gap decomposition, and A vs. D 20 km single-factor unlocking (`road-only`, `pop-only`, `both-required`, `joint`, `pop sole lock`) |
| **Table S11c (Regional access-bottleneck Shapley)** | `data/aggregates/matrix_2x2_country_shapley.csv`, `data/aggregates/si_access_shapley_country_endpoints.csv` | Upstream 3-factor Shapley decomposition on L2.5 across A and D networks | Global and USA/CHN/IND/BRA/CAN/AUS road, grid and population-centre shares at core lower and upper endpoints |
| **Table S11d (2081–2100 multi-rate scaling, 3 rules × 5 paces)** | `data/aggregates/cross_sensitivity_d_economic.csv`, `data/aggregates/infrastructure_growth.csv`, `data/aggregates/infrastructure_multiples_v18.csv`, `data/aggregates/bottleneck_counterfactual.csv` | Upstream reference script `src/analysis/cross_sensitivity_d_economic.py` + `src/pipeline/fig5.py` over 84 CMIP6 waterbody partitions | Unanchored (`1995–2014` baseline, matching Tables S7–S10) and anchored (`2019–2023` baseline, matching Fig. 5e) 4-SSP × 3-ESM gains across fixed-width, primary probability and upper-bound scaling rules (`1×, 2×, 2.5×, 3×, 10×`) |
| **Table S11e (Equivalent land area & gross CO2 / lifecycle CO2eq)** | `data/aggregates/ablations_and_cobenefits.csv`, `data/aggregates/table_s11_structural_sensitivities.csv` | Upstream A/D deployed surface area (`100 W/m^2`) + IEA 2024 (`445 g CO2/kWh`) & IPCC AR5 Annex III Table A.III.2 (`760 / 820 g CO2eq/kWh`) benchmarks | Capacity-equivalent ground-mounted land (`1.5–2.5 ha/MW`, `20–30 W/m^2`) and gross direct CO2 / lifecycle coal CO2eq displacement |
| **Table S2 / ED Table 2 (Cross-model LLM consistency & signed bias)** | `data/llm_scores/audit_pairs.csv`, `data/aggregates/cross_sensitivity_d_economic.csv` | Offline: `python3 -B -m src.verify.reproduce_manuscript_headlines --data-dir data --results-dir <out>`; Upstream reference: `src/analysis/cross_sensitivity_d_economic.py` | 471 stratified audit groups (`MAD`, Pearson `r`, Spearman `rho`, signed mean bias primary minus secondary) |
| **Table S12 (18 polygon-verified operating FPV hosts)** | `data/aggregates/table_s12_operating_hosts_verified.csv`, `data/aggregates/table_s12_strict_l2_fisher_summary.json`, `data/aggregates/operating_fpv_enrichment.csv` | Offline: `python3 -B -m src.pipeline.operating_site_enrichment`; Upstream: GEM/OSM polygon matching & A/D network Fisher exact tests | Two-sided uncorrected per-test Fisher exact enrichment for reservoir share, 10 km vector road, joint 20 km road & 25 km grid-or-hydropower corridor, and global vs. strictly L2-conditioned L3 across A and D networks |

**Self-contained offline verification commands (packaged aggregates, no `$FPV_DATA_ROOT` or upstream caches required):**

```bash
python3 -B -m src.verify.verify_checksums                                                   # 97/97 PASS
python3 -B -m src.verify.reproduce_manuscript_headlines --data-dir data --results-dir <out> # 51/51 PASS
python3 -B -m src.pipeline.operating_site_enrichment \
  --enrichment-csv data/aggregates/operating_fpv_enrichment.csv \
  --out-json <out>/operating_fpv_fisher_audit.json
```
