# Data Licensing, Upstream Attribution, and Redistribution Policy

## 1. Repository Licensing Scope

- **Author-written source code (`src/`, `scripts/`)**: Released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Author-created aggregate research outputs, synthetic smoke-test benchmarks, and contextual score mappings (`data/`)**: Offered under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** (`https://creativecommons.org/licenses/by/4.0/`), to the extent the authors hold copyright.

To strictly respect third-party terms of use and redistribution treaties, **no restricted raw geospatial polygons, proprietary dam attributes, third-party population rasters, raw national IEA consumption rows, or OpenStreetMap raw line geometries are redistributed in this package**. Users running Tier 3 full-inventory geospatial preprocessing (`REPRODUCE.md`) must obtain upstream datasets directly from their official providers under the terms documented below.

---

## 2. Upstream Dataset Attribution and Redistribution Terms

### 2.1 Core Water-Body, Meteorological, Environmental, and Infrastructure Inputs

| Upstream Dataset | Version / Period | Role in Assessment | Provider / Official DOI or URL | Upstream License & Redistribution Policy |
| :--- | :--- | :--- | :--- | :--- |
| **HydroLAKES** | v1.0 | Natural and controlled lake polygons ($\ge 1\ \mathrm{km}^2$), shared water-body identities, and mean water depth ($>50\ \mathrm{m}$ bathymetry constraint) | Messager et al. (2016), *Nature Communications*, `https://doi.org/10.1038/ncomms13603`; `https://www.hydrosheds.org/products/hydrolakes` | **CC BY 4.0** (HydroSHEDS). Raw polygons are not bundled; obtain from HydroSHEDS. |
| **GeoDAR & GRanD** | GeoDAR v1.1; GRanD v1.3 | Global reservoir inventory ($\ge 0.01\ \mathrm{km}^2$), polygon deduplication, and hydropower association | Wang et al. (2022), *ESSD*, `https://doi.org/10.5194/essd-14-1869-2022` (Zenodo `10.5281/zenodo.6163413`); Lehner et al. (2011), *Front. Ecol. Environ.*, `https://doi.org/10.1890/100125` | GeoDAR v1.1 is **CC BY 4.0**; GRanD v1.3 academic/non-commercial terms restrict redistribution of proprietary dam attributes. Excluded from public bundle. |
| **NASA POWER** | Release 10 (2019–2023) | Monthly solar irradiation, air temperature, and wind speed for theoretical yield ($Y_i$) and FPV thermal model | NASA Langley Research Center POWER Project, `https://power.larc.nasa.gov/` | **U.S. Government Open Data / CC0-equivalent** (attribution required). Raw grids obtained via NASA POWER API/archive. |
| **ERA5** | 2019–2023 monthly climatology; 1991–2020 hourly 10-m wind gusts | Monthly meteorology for Penman-adapted evaporation savings; Gumbel 50-year 3-s extreme gust ($\le 58\ \mathrm{m\,s^{-1}}$) and operational wind downtime ($>20\ \mathrm{m\,s^{-1}}$) | Hersbach et al. (2020), *Q. J. R. Meteorol. Soc.*, `https://doi.org/10.1002/qj.3803`; Copernicus Climate Data Store (CDS), `https://cds.climate.copernicus.eu/` | **Copernicus C3S Licence (CC-BY-4.0 compatible)**. Contains modified Copernicus Climate Change Service information (2026); neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. |
| **WDPA (Protected Planet) & Ramsar** | June 2026 retrieval | Strict conservation constraint (IUCN Categories I–IV under core setting; all WDPA + Ramsar sites under conservative setting) | UNEP-WCMC and IUCN, `https://www.protectedplanet.net/en/legal`; Ramsar Sites Information Service, `https://rsis.ramsar.org/` | **Restricted redistribution**: Protected Planet legal terms prohibit third-party redistribution or sublicensing of raw polygons and site-level membership flags without prior written permission. Completely excluded from public bundle. |
| **GLEV** | 1991–2018 (336 monthly steps) | Historical observed dry-up, unconfirmed water persistence, and minimum-to-median low-water surface ratio ($A_{\min,i}/A_{\mathrm{med},i} \ge A_{L1,i}/A_i$) | Zhao et al. (2022), *Water Resources Research*, `https://doi.org/10.1029/2022WR032279` | Publicly archived research dataset (attribution required). Raw monthly time series are referenced via provenance hashes and not bundled. |
| **GRIP** | GRIP4 (5-arcminute road-density raster & SSP road tables) | Onshore road proximity constraint ($\le 10\ \mathrm{km}$) and SSP national linear road growth baselines | Meijer et al. (2018), *Environmental Research Letters*, `https://doi.org/10.1088/1748-9326/aabd42`; `https://www.globio.info/download-grip-dataset` | **CC BY 4.0** (PBL Netherlands Environmental Assessment Agency). Raw rasters obtained from GLOBIO. |
| **OpenStreetMap (OSM) Power Lines** | World Bank 2016 transmission distribution; 2026 GMWID & GridGrapher sensitivity snapshots | Power-grid proximity constraint ($\le 25\ \mathrm{km}$) and 2026 updated transmission sensitivity verification | OpenStreetMap contributors (`https://www.openstreetmap.org/copyright`); World Bank EnergyData.info (`https://energydata.info/`); GMWID & GridGrapher 2026 OSM extractions | **Open Database License (ODbL 1.0)**. Map data copyrighted by OpenStreetMap contributors and available from `https://www.openstreetmap.org`. No OSM geometries or site-level distance tables are bundled here; any derivative table released separately must retain ODbL 1.0 share-alike terms. |
| **LandScan** | LandScan Global 2024 | Contiguous population-centre derivation ($\ge 400\ \mathrm{people\ km^{-2}}$ and $\ge 1{,}000$ total inhabitants; $\le 10\ \mathrm{km}$ proximity constraint) | Oak Ridge National Laboratory (ORNL), Lebakula et al. (2025), `https://landscan.ornl.gov/` | **ORNL LandScan Terms of Use** (registered access; raw rasters and site-level distance outputs are excluded from public redistribution). |

### 2.2 Supplementary Physical, Socioeconomic, and Climate Scenario Datasets

| Upstream Dataset | Version / Period | Role in Assessment | Official DOI or URL & License Terms |
| :--- | :--- | :--- | :--- |
| **LI-CCR & Woolway et al.** | LI-CCR (2002–2020); Woolway et al. (1991–2020) | Satellite lake-ice cover duration ($>182.5\ \mathrm{d\,yr^{-1}}$ constraint) and global lake FPV yield benchmark | Jiang et al. (2026); Woolway et al. (2024), *Nature Water*, `https://doi.org/10.1038/s44221-024-00251-4` (cite original publications; raw site tables not redistributed). |
| **STORM** | 50-year return period | Tropical-cyclone 10-min maximum sustained wind speed converted to 3-s gust ($1.4\,U^{\mathrm{TC}}_{50,i}$) | Bloemendaal et al. (2020), *Scientific Data*, `https://doi.org/10.1038/s41597-020-0381-2` (**CC BY 4.0**). |
| **GLOBathy** | v1.0 | Modelled maximum bathymetry for water-depth sensitivity experiments | Khazaei et al. (2022), *Scientific Data*, `https://doi.org/10.1038/s41597-022-01132-9` (**CC BY 4.0**). |
| **Natural Earth** | Admin-0 v5.1.1 | Country and continent spatial assignment | `https://www.naturalearthdata.com/` (**Public Domain / CC0**). |
| **IEA Electricity Statistics** | 2023 final consumption; 2023 Electricity Grids report | National electricity-demand matching across 142 countries (25,090 TWh) and global 1M km yr⁻¹ grid baseline | International Energy Agency (`https://www.iea.org/`). Per-country raw IEA consumption figures are excluded from public tables; only author-computed aggregate ratios and threshold counts are bundled. |
| **Calcaterra et al. Cost of Capital & IMAGE PV CapEx** | 2024 release | National empirical photovoltaic WACC, regional fallback medians, SSP WACC trajectories, and IMAGE PV CapEx learning curves | Calcaterra et al. (2024), *Nature Energy*, Zenodo `https://doi.org/10.5281/zenodo.11545407` (**CC BY 4.0**; modified national trajectory lookups included with attribution). |
| **Wang et al. 1-km SSP Population** | SSP1–SSP5 (2020–2100) | Future 30-arcsecond population-centre evolution | Wang et al. (2022), *Scientific Data*, Figshare `https://doi.org/10.6084/m9.figshare.19608594` (**CC BY 4.0**; raw rasters not bundled). |
| **CMIP6 & TerraClimate** | MPI-ESM1-2-LR, MRI-ESM2-0, UKESM1-0-LL; TerraClimate 1995–2014 | 2020s–2090 multi-scenario temperature, solar radiation, and wind projections anchored to TerraClimate baseline | Eyring et al. (2016), *GMD*; Abatzoglou et al. (2018), *Scientific Data*, `https://doi.org/10.1038/sdata.2017.191` (**CC BY 4.0 / CC BY-SA 4.0** per modelling group). |
| **Global Energy Monitor (GEM)** | Global Solar Power Tracker (Feb 2026) | Independent verification of operating inland-water FPV installations ($N=18$ strict / $22$ expanded) | Global Energy Monitor (`https://globalenergymonitor.org/`, **CC BY 4.0**). |

---

## 3. Statutory Disclaimers

1. **Modification Notice (CC BY 4.0 / Copernicus)**: Bundled aggregate tables and national WACC/CapEx trajectory summaries represent derived analytical outputs computed by the authors from the upstream products cited above.
2. **Non-Endorsement**: None of the upstream data providers (HydroSHEDS, NASA, ECMWF/Copernicus, UNEP-WCMC/IUCN, ORNL, PBL, OpenStreetMap Foundation, IEA, CMIP6 modelling groups, or Zenodo/Figshare authors) endorse this study or its conclusions.
3. **Contextual LLM Judgments**: The bundled contextual entity scores (`data/llm_scores/`) represent recorded large language model judgments over coarse water-body type, ecoregion, climate zone, and administrative context; they do not constitute field ecological surveys, statutory permitting measurements, or redistributed geospatial boundaries.
