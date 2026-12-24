Global floating PV potential | derived verification data | 2026-12-24
Network: GRIP4 all mapped road classes, 2026 GMWID OSM line, hydropower credit. Population tolerance 0.95 km. Upper grid tolerance 2.5 km.
All energies are TWh/year unless otherwise named. Core protection, restricted missing-score rule. Current endpoints also report conservative protection.
host_energy: inventory host totals from both core endpoints. L25 means cost-viable energy before access.
factor_names and coalitions: subset bits and generation left with the indicated constraints active. shapley_check: independent frozen ledger for comparison.
access_masks: for L25, failure bits road=1, grid=2, population=4. Grid stays at 25 km. Twenty km pricing is the road + grid engineering case, distinct from future population delivery.
transmission: station-level aggregation by climate model and pathway. static is retained. static_strict reprices local sites. Feeder availability is prorated in the notebook. extra columns use a reach ramp starting at 10.95 km. Project costs are computed before present-day anchoring, at USD 100/MWh, 500k/km roads, 300k/km max(grid,population), 8% over 25 years.
sensitivity_key: L3 host totals for uniform 10% coverage with a recalculated low-water test, and for removal of automatic hydropower grid credit under default coverage.
full_distance_pricing: present-day plant plus road and grid costs with a USD 100/MWh cap applied across the entire cost-viable pool. Near means road <=20 km and effective grid <=25 km. The denominator for the near share is all passing energy, without a population gate.
country_access_500km: lower-endpoint national additions when road, grid and population thresholds are jointly relaxed to 500 km.
remote_bins: affordable 2090 increments by effective population distance, first interval (10.95,20], last (250,infinity). Feeder completion is discrete. The 9.05 km first remote interval uses the nominal 10 km bin width for Fig. 5e.
delivery_108: matched 2090 averages of three climate models and four SSPs for each parameter set. cap 125 retains the original plant-only <=100 pool. Population changes use SSP transitions applied to LandScan. 
fig4_all_country_benefits: generation, covered area and evaporation in km3/year. The demand sample covers 142 countries. National demand shares are percentages rounded to two decimals. Country consumption volumes are excluded. Global shares use matched generation and the published aggregate of 25,090 TWh.
operating_hosts: the same 18 inventory IDs at both endpoints. background: disjoint counts excluding those IDs. case_check: two-sided Fisher reference values, unadjusted. Site selection is nonrandom.
These tables reproduce summary statistics, not raw climate simulations or commercial dispatch.
