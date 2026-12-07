"""Core physical-economic, evaporation, attribution, and weight-reconstruction modules."""

from .fpv_thermal import (
    DAYS_IN_MONTH,
    PRIMARY_SCENARIO,
    SCENARIOS,
    ThermalScenario,
    annual_specific_yield,
    cell_temperature,
    monthly_poa_irradiation,
)
from .fpv_hierarchy_kernel import (
    compute_continuous_connection_lcoe,
    compute_gini_coefficient,
    compute_lcoe_usd_mwh,
    compute_shapley_losses,
    compute_stepwise_ledger,
    deployed_footprint_km2,
    evaluate_multi_rate_network_expansion,
    evaluate_three_level_hierarchy,
)
from .fpv_evaporation import compute_penman_water_savings
from .llm_score_reconstructor import reconstruct_waterbody_weights

__all__ = [
    "DAYS_IN_MONTH",
    "PRIMARY_SCENARIO",
    "SCENARIOS",
    "ThermalScenario",
    "annual_specific_yield",
    "cell_temperature",
    "monthly_poa_irradiation",
    "compute_continuous_connection_lcoe",
    "compute_gini_coefficient",
    "compute_lcoe_usd_mwh",
    "compute_shapley_losses",
    "compute_stepwise_ledger",
    "deployed_footprint_km2",
    "evaluate_multi_rate_network_expansion",
    "evaluate_three_level_hierarchy",
    "compute_penman_water_savings",
    "reconstruct_waterbody_weights",
]
