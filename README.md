# Global floating photovoltaic potential

This repository provides the versioned research archive for **Present and future global floating photovoltaic potential at theoretical, practical and economic levels**.

## Current experiment: v1.1.0-llm-v124-v125

Start with the [current release](https://github.com/YonganZhang/global-fpv-evidence-bounds/releases/tag/v1.1.0-llm-v124-v125), or its [version-specific documentation](releases/v1.1.0-llm-v124-v125/README.md).

The current assessment uses theoretical potential (L1), practical potential (L2) and economic potential (L3). The core reference estimates are 16,713, 4,702–5,277 and 797–1,803 TWh per year, respectively. The frozen v124 scoring experiment and v125 evaporation calculations provide the numerical reference for this version.

### Contents

- Original task protocols, 4,701 accepted primary responses and 471 comparison responses.
- The 199,976-waterbody group map, derived scores and comparison pairs.
- Source snapshots for inference, response processing, score mapping and downstream calculations.
- Aggregate present and future outputs, the Jin-adapted water results, and an example of the score-to-weight calculation.
- Executable offline validation and reconstruction scripts, with [validation reports](release_checks/v1.1.0-llm-v124-v125/).

## Run the offline reconstruction

From a clone of this repository:

```bash
cd releases/v1.1.0-llm-v124-v125
python -m pip install -r requirements.txt
python validate.py --report ../../llm-release-validation.json
python reproduce.py --out ../../llm-reconstruction
```

These commands use saved responses and aggregate outputs. They verify the archive and reconstruct the waterbody scores, group mappings, score-to-weight example, headline ratios and reported climate-change ranges. They require no model credentials and make no new inference calls.

## Run the physical and geospatial stages

The original calculation source is preserved in the release's `historical_source/` directory. The physical and geospatial stages use provider datasets and the original intermediate inputs listed in `provenance/numerical_contract_original.json`; the evaporation stage also uses `provenance/water_contract_original.json`. Restore those inputs at the recorded paths and follow the version-specific workflow in the [release documentation](releases/v1.1.0-llm-v124-v125/README.md).

## Licences and citation

Code is released under the MIT licence. Data access and reuse conditions are described in the current release's [DATA_LICENSES.md](releases/v1.1.0-llm-v124-v125/DATA_LICENSES.md). Cite version `v1.1.0-llm-v124-v125` using its [CITATION.cff](releases/v1.1.0-llm-v124-v125/CITATION.cff) and frozen release record.

## Earlier versions

The root-level workflow, manuscript and data files belong to the [historical v118 release](https://github.com/YonganZhang/global-fpv-evidence-bounds/tree/v1.0.2-v118). Its documentation remains available for version history. The current experiment's inputs, results and reproduction commands are organised under `releases/v1.1.0-llm-v124-v125/` as linked above.
