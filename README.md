# Spatiotemporal evolution of global three-level floating photovoltaic potential

[中文](README.zh-CN.md) · [Reproduction guide](REPRODUCE.md) · [Data provenance](DATA_LICENSES.md) · [Citation](CITATION.cff)

The primary network uses all GRIP4 vector road classes and the 2026 GMWID transmission snapshot. The offline workflow checks the published aggregates against independent ledgers, reconstructs contextual weights for 199,976 water bodies and evaluates the delivery trajectories.

| Quantity | Core lower | Core upper |
|---|---:|---:|
| L1, TWh/yr | 16,735 | 16,735 |
| L2, TWh/yr | 3,986 | 4,561 |
| L2.5, TWh/yr | 2,587 | 3,021 |
| L3, TWh/yr | 1,442 | 1,778 |
| Reservoir share of L3 | 70.1% | 75.4% |
| Evaporation savings on sites with meteorological inputs, km³/yr | 26.4 | 32.8 |
| Countries reaching 10% of annual consumption, out of 142 | 44 | 52 |

The full L3 envelope across the two protection settings is 1,015–1,778 TWh/yr. The lower core reference gains 297.3 TWh/yr when road and population limits increase jointly to 20 km. For 2090 the 100 km population-centre radius gives 3,018 TWh/yr in total, averaged over twelve model and scenario combinations. Applying delivery costs to existing local potential as well gives 3,015 TWh/yr.

## Run locally

Use Python 3.11 with the dependencies in [requirements.txt](requirements.txt). After installation the checks run offline.

```bash
python3 -m pip install -r requirements.txt
bash scripts/run_reproduction.sh
```

For a standalone run, open [the notebook](FPV_NatureSustainability_Repro_Colab.ipynb) and run all cells. Its embedded archive matches [the ZIP](repro_bundle.zip) and [the extracted files](repro_bundle/). The notebook validates 169 items with an archive and 168 with a directory, which skips the archive digest.

## Evidence

- [Current totals](data/aggregates/global_summary.csv) and [national totals](data/aggregates/country_summary.csv) cover four present-day endpoints. [Future counterfactuals](data/aggregates/bottleneck_counterfactual_endpoints.csv) keep individual climate windows separate.
- [Shapley ledger](data/aggregates/fig2c_shapley_ledger.csv) contains six environmental and eight technical and economic factors. [Access curves](data/aggregates/access_threshold_curves.csv) quantify distance changes.
- [Delivery increments](data/aggregates/transmission.csv) and [remote distance bands](data/aggregates/remote_bins.csv) support the five delivery levels. [Capacity pricing](data/aggregates/S11h_capacity_tiered_delivery.csv) is an additional stress test.
- [Weight](data/aggregates/llm_alpha_v2.csv), [missing-score and financing](data/aggregates/llm_penalty_and_fin_v2.csv), [cost threshold](data/aggregates/lcoe_threshold_v2.csv) and [agreement](data/aggregates/cross_model_icc_v2.csv) tables document additional sensitivities.
- [Historical tables](data/legacy_2016_raster/) and [historical assets](docs/legacy_assets/) preserve previous benchmarks and network comparisons. They are excluded from the primary numerical workflow.

Code is available under [MIT](LICENSE). Author-created aggregates are subject to [the data terms](DATA_LICENSES.md). The repository and notebook omit IEA 2023 country-level electricity consumption volumes. They report derived demand shares rounded to two decimal places, threshold flags and aggregate results. The matched global share uses the combined generation of 142 countries and their published total of 25,090 TWh.
