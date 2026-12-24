"""Three-level plus cost-viable (L1, L2, L2.5, L3) physical-economic hierarchy kernel.

Implements the exact equations in Methods Sections 1-4:
- Prescribed footprint A_{L1,i} = min(c_t * A_i, 30 km^2) (30% on reservoirs, 10% on lakes),
  packing density 0.10 kW m^-2.
- Six environmental constraints incorporating ice cover (<=182.5 days), protected areas,
  observed dry-up, unconfirmed water persistence, minimum low-water surface ratio, and
  contextual ecological area fraction w_{e,i}.
- Eight techno-economic constraints incorporating mean water depth (<=50 m), 50-year 3-s
  extreme wind gust (<=58 m s^-1), road access (<=10 km), power-grid or hydropower access
  (<=25 km), population-centre proximity (10 km plus 0.95 km LandScan allowance), discounted LCOE (<=100 USD MWh^-1),
  contextual regional development fraction w_{d,i}, and wind-induced downtime share f_i.
- Intermediate cost-viable potential (L2.5) isolating onshore access bottlenecks.
- Stepwise constraint-accounting ledger, exact order-independent Shapley attribution,
  Lorenz/Gini spatial concentration, continuous full-distance connection-cost LCOE, and
  multi-rate (0.1x-10x) density-scaled network expansion projections.
"""

from __future__ import annotations

import itertools
import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

RESERVOIR_COVERAGE = 0.30
LAKE_COVERAGE = 0.10
MAX_SITE_FOOTPRINT_KM2 = 30.0
CAPACITY_DENSITY_KW_M2 = 0.10  # 100 MWp per km^2

ICE_MAX_DAYS = 182.5
DEPTH_MAX_M = 50.0
GUST50_MAX_MS = 58.0
ROAD_MAX_KM = 10.0
GRID_MAX_KM = 25.0
POPULATION_MAX_KM = 10.0  # nominal threshold
LANDSCAN_ALLOWANCE_KM = 0.95  # half-cell allowance on raw distances, applied once
LCOE_MAX_USD_MWH = 100.0

DEFAULT_CAPEX_USD_KWP = 900.0
DEFAULT_OM_FRACTION = 0.02
PROJECT_LIFETIME_YEARS = 25
ANNUAL_DEGRADATION = 0.005

ROAD_CAPEX_USD_PER_KM = 500_000.0
GRID_CAPEX_USD_PER_KM = 300_000.0
CONNECTION_DISCOUNT_RATE = 0.08


def deployed_footprint_km2(
    area_km2: np.ndarray,
    wb_type: Sequence[str] | np.ndarray,
    *,
    reservoir_coverage: float = RESERVOIR_COVERAGE,
    lake_coverage: float = LAKE_COVERAGE,
    max_footprint_km2: float = MAX_SITE_FOOTPRINT_KM2,
) -> np.ndarray:
    """Compute prescribed theoretical FPV footprint min(c_t * A_i, 30 km^2)."""
    area = np.asarray(area_km2, dtype=float)
    types = pd.Series(wb_type, dtype="string").str.lower().to_numpy()
    if (area < 0.0).any() or not np.isfinite(area).all():
        raise ValueError("Water-body area_km2 must be finite and non-negative")
    if not np.isin(types, ["reservoir", "lake"]).all():
        raise ValueError("wb_type entries must be 'reservoir' or 'lake'")
    coverage = np.where(types == "reservoir", reservoir_coverage, lake_coverage)
    return np.minimum(coverage * area, max_footprint_km2)


def compute_lcoe_usd_mwh(
    specific_yield_kwh_kwp: np.ndarray,
    wacc: np.ndarray | float,
    *,
    capex_usd_kwp: np.ndarray | float = DEFAULT_CAPEX_USD_KWP,
    maintenance_multiplier: np.ndarray | float = 1.0,
    downtime_share: np.ndarray | float = 0.0,
    om_fraction: float = DEFAULT_OM_FRACTION,
    lifetime_years: int = PROJECT_LIFETIME_YEARS,
    degradation_rate: float = ANNUAL_DEGRADATION,
) -> np.ndarray:
    """Evaluate discounted levelized cost of electricity (USD MWh^-1) per Methods Eq. (6)."""
    y = np.asarray(specific_yield_kwh_kwp, dtype=float)
    f = np.asarray(downtime_share, dtype=float)
    m = np.asarray(maintenance_multiplier, dtype=float)
    c0 = np.asarray(capex_usd_kwp, dtype=float)
    r = np.asarray(wacc, dtype=float)

    effective_yield = y * (1.0 - f)
    if (effective_yield <= 0.0).any() or not np.isfinite(effective_yield).all():
        raise ValueError("Effective annual specific yield y*(1-f) must be finite and strictly positive")
    if (r <= -1.0).any() or not np.isfinite(r).all():
        raise ValueError("Discount rate (WACC) must be finite and > -1")

    years = np.arange(1, lifetime_years + 1, dtype=float)
    discount = (1.0 + r[..., None]) ** (-years)
    opex_annuity = discount.sum(axis=-1)
    energy_annuity = (((1.0 - degradation_rate) ** (years - 1.0)) * discount).sum(axis=-1)

    numerator = c0 * (1.0 + om_fraction * m * opex_annuity)
    denominator = effective_yield * energy_annuity
    return 1000.0 * numerator / denominator


def contextual_weights_from_scores(
    scores_5col: np.ndarray,
    *,
    alpha: float = 0.5,
    missing_case: str = "restricted",
    disable_component: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform 5-column contextual scores [s_e, s_m, s_n, s_f, p] into (w_e, w_d, m).

    - w_e = 1 - alpha * (1 - s_e) in [1 - alpha, 1]
    - q   = clip((s_n + s_f)/2 + p, 0, 1); w_d = 1 - alpha * (1 - q) in [1 - alpha, 1]
    - m   = 1 + alpha * (1 - s_m) in [1, 1 + alpha]
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"Weight influence alpha must lie in [0, 1], got {alpha}")
    if missing_case not in {"restricted", "unadjusted"}:
        raise ValueError(f"Unknown missing_case: {missing_case}")
    raw = np.asarray(scores_5col, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError("scores_5col must have shape (N, 5)")
    defaults = np.array([0.0, 0.0, 0.0, 0.0, -0.15] if missing_case == "restricted" else [1.0, 1.0, 1.0, 1.0, 0.0])
    vals = np.where(np.isnan(raw), defaults[None, :], raw)
    if ((vals[:, :4] < 0.0) | (vals[:, :4] > 1.0)).any() or ((vals[:, 4] < -0.15) | (vals[:, 4] > 0.15)).any():
        raise ValueError("Contextual scores fall outside elicited domain")

    w_e = 1.0 - alpha * (1.0 - vals[:, 0])
    m = 1.0 + alpha * (1.0 - vals[:, 1])
    q = np.clip(0.5 * (vals[:, 2] + vals[:, 3]) + vals[:, 4], 0.0, 1.0)
    w_d = 1.0 - alpha * (1.0 - q)

    if disable_component == "ecology":
        w_e = np.ones_like(w_e)
    elif disable_component == "maintenance":
        m = np.ones_like(m)
    elif disable_component == "development":
        w_d = np.ones_like(w_d)
    elif disable_component is not None:
        raise ValueError(f"Unknown disable_component: {disable_component}")
    return w_e, w_d, m


def evaluate_three_level_hierarchy(
    df: pd.DataFrame,
    *,
    endpoint: str = "lower",
    protection: str = "core",
    alpha: float = 0.5,
    missing_case: str = "restricted",
    lcoe_cutoff_usd_mwh: float = LCOE_MAX_USD_MWH,
    road_threshold_km: float = ROAD_MAX_KM,
    grid_threshold_km: float = GRID_MAX_KM,
    pop_threshold_km: float = POPULATION_MAX_KM,
    pop_allowance_km: float = LANDSCAN_ALLOWANCE_KM,
    reservoir_coverage: float = RESERVOIR_COVERAGE,
    lake_coverage: float = LAKE_COVERAGE,
    disable_component: str | None = None,
) -> pd.DataFrame:
    """Evaluate L1, L2, L2.5 (cost-viable), and L3 potentials across water bodies.

    Required DataFrame columns:
      wb_id, wb_type, area_km2, specific_yield_kwh_kwp,
      ice_days (or the archived boolean ice_area_pass), in_wdpa_i_iv, in_wdpa_any_or_ramsar,
      dryup_known, no_observed_dryup, min_to_median_area_ratio,
      depth_mean_m, gust50_ms, wind_downtime_share,
      road_dist_lower_km, road_dist_upper_km,
      grid_dist_lower_km, grid_dist_upper_km, has_hydropower,
      pop_center_dist_km, wacc, capex_usd_kwp,
      score_ecology, score_maintenance, score_support, score_finance, score_province_offset
    """
    if endpoint not in {"lower", "upper"}:
        raise ValueError(f"endpoint must be 'lower' or 'upper', got {endpoint}")
    if protection not in {"core", "conservative"}:
        raise ValueError(f"protection must be 'core' or 'conservative', got {protection}")

    is_lower = endpoint == "lower"
    area = df["area_km2"].to_numpy(float)
    footprint = deployed_footprint_km2(
        area,
        df["wb_type"],
        reservoir_coverage=reservoir_coverage,
        lake_coverage=lake_coverage,
    )
    footprint_frac = np.where(area > 0.0, footprint / area, 0.0)

    # Installed capacity P_i (MWp) and theoretical generation G_{L1,i} (GWh yr^-1)
    capacity_mwp = footprint * (CAPACITY_DENSITY_KW_M2 * 1000.0)
    specific_yield = df["specific_yield_kwh_kwp"].to_numpy(float)
    l1_gwh = capacity_mwp * specific_yield / 1000.0

    # --- 6 Environmental Constraints (L1 -> L2) ---
    if "ice_area_pass" in df:
        gate = df["ice_area_pass"]
        if gate.isna().any() or not pd.api.types.is_bool_dtype(gate):
            raise ValueError("ice_area_pass must contain complete boolean flags")
        pass_ice = gate.to_numpy(bool)
    else:
        ice_days = df["ice_days"].to_numpy(float)
        pass_ice = np.where(np.isfinite(ice_days), ice_days <= ICE_MAX_DAYS, not is_lower)

    protected = (
        df["in_wdpa_i_iv"].to_numpy(bool)
        if protection == "core"
        else (df["in_wdpa_any_or_ramsar"].to_numpy(bool) | df["in_wdpa_i_iv"].to_numpy(bool))
    )
    pass_protection = ~protected

    dry_known = df["dryup_known"].to_numpy(bool)
    no_dry = df["no_observed_dryup"].to_numpy(bool)
    pass_observed_dry = ~dry_known | no_dry
    pass_unconfirmed_dry = dry_known if is_lower else np.ones(len(df), dtype=bool)

    wl_ratio = df["min_to_median_area_ratio"].to_numpy(float)
    wl_known = np.isfinite(wl_ratio)
    pass_water_surface = np.where(wl_known, wl_ratio >= footprint_frac, not is_lower)

    scores = df[
        ["score_ecology", "score_maintenance", "score_support", "score_finance", "score_province_offset"]
    ].to_numpy(float)
    w_e, w_d, m_mult = contextual_weights_from_scores(
        scores, alpha=alpha, missing_case=missing_case, disable_component=disable_component
    )

    env_pass = pass_ice & pass_protection & pass_observed_dry & pass_unconfirmed_dry & pass_water_surface
    l2_gwh = l1_gwh * env_pass * w_e

    # --- 8 Techno-Economic Constraints (L2 -> L2.5 & L3) ---
    depth = df["depth_mean_m"].to_numpy(float)
    pass_depth = np.where(np.isfinite(depth), depth <= DEPTH_MAX_M, not is_lower)

    gust50 = df["gust50_ms"].to_numpy(float)
    pass_wind = np.where(np.isfinite(gust50), gust50 <= GUST50_MAX_MS, not is_lower)

    road_col = "road_dist_upper_km" if is_lower else "road_dist_lower_km"
    road_dist = df[road_col].to_numpy(float)
    pass_road = np.where(np.isfinite(road_dist), road_dist <= road_threshold_km, not is_lower)

    grid_col = "grid_dist_upper_km" if is_lower else "grid_dist_lower_km"
    grid_dist = df[grid_col].to_numpy(float)
    hydropower = df["has_hydropower"].to_numpy(bool)
    pass_grid = hydropower | np.where(np.isfinite(grid_dist), grid_dist <= grid_threshold_km, not is_lower)

    pop_dist = df["pop_center_dist_km"].to_numpy(float)
    if not np.isfinite(pop_allowance_km) or pop_allowance_km < 0:
        raise ValueError("Population distance allowance must be finite and non-negative")
    pass_pop = np.where(np.isfinite(pop_dist), pop_dist <= pop_threshold_km + pop_allowance_km, not is_lower)

    downtime = np.clip(df["wind_downtime_share"].to_numpy(float), 0.0, 0.99)
    lcoe = compute_lcoe_usd_mwh(
        specific_yield,
        df["wacc"].to_numpy(float),
        capex_usd_kwp=df["capex_usd_kwp"].to_numpy(float),
        maintenance_multiplier=m_mult,
        downtime_share=downtime,
    )
    pass_cost = lcoe <= lcoe_cutoff_usd_mwh

    plant_site_pass = pass_depth & pass_wind & pass_cost
    access_only_pass = pass_road & pass_grid & pass_pop
    tech_pass = plant_site_pass & access_only_pass

    l25_gwh = l2_gwh * plant_site_pass * w_d * (1.0 - downtime)
    l3_gwh = l2_gwh * tech_pass * w_d * (1.0 - downtime)
    locked_gwh = l25_gwh - l3_gwh

    out = pd.DataFrame(
        {
            "wb_id": df["wb_id"].to_numpy(),
            "wb_type": df["wb_type"].to_numpy(),
            "footprint_km2": footprint,
            "capacity_mwp": capacity_mwp,
            "L1_gwh": l1_gwh,
            "L2_gwh": l2_gwh,
            "L25_gwh": l25_gwh,
            "L3_gwh": l3_gwh,
            "locked_access_gwh": locked_gwh,
            "lcoe_usd_mwh": lcoe,
            "w_e": w_e,
            "w_d": w_d,
            "maintenance_multiplier": m_mult,
            "wind_downtime_share": downtime,
            "pass_ice": pass_ice,
            "pass_protection": pass_protection,
            "pass_observed_dry": pass_observed_dry,
            "pass_unconfirmed_dry": pass_unconfirmed_dry,
            "pass_water_surface": pass_water_surface,
            "env_pass": env_pass,
            "pass_depth": pass_depth,
            "pass_wind": pass_wind,
            "pass_road": pass_road,
            "pass_grid": pass_grid,
            "pass_pop": pass_pop,
            "pass_cost": pass_cost,
            "plant_site_pass": plant_site_pass,
            "access_only_pass": access_only_pass,
            "tech_pass": tech_pass,
            "L2_footprint_km2": footprint * env_pass * w_e,
            "L3_footprint_km2": footprint * env_pass * w_e * tech_pass * w_d,
        }
    )
    return out


def compute_stepwise_ledger(evaluated: pd.DataFrame) -> dict[str, float]:
    """Compute exact 14-factor stepwise potential-reduction ledger (GWh yr^-1) per Methods Eq. (9).

    Verifies exact ledger closure at machine precision for both L1 -> L2 and L2 -> L3.
    """
    l1 = evaluated["L1_gwh"].to_numpy(float)
    l2 = evaluated["L2_gwh"].to_numpy(float)
    l3 = evaluated["L3_gwh"].to_numpy(float)

    # Environmental sequence: ice -> protection -> observed_dry -> unconfirmed_dry -> water_surface -> w_e
    rem = np.ones(len(evaluated), dtype=bool)
    env_losses: dict[str, float] = {}
    for name, col in [
        ("env_climate_ice", "pass_ice"),
        ("env_conservation", "pass_protection"),
        ("env_observed_dryup", "pass_observed_dry"),
        ("env_unknown_dryup", "pass_unconfirmed_dry"),
        ("env_water_level", "pass_water_surface"),
    ]:
        ok = evaluated[col].to_numpy(bool)
        fail_here = rem & (~ok)
        env_losses[name] = float(l1[fail_here].sum())
        rem = rem & ok
    env_losses["env_ecological_area"] = float((l1[rem] * (1.0 - evaluated["w_e"].to_numpy(float)[rem])).sum())

    # Techno-economic sequence: depth -> wind -> road -> grid -> pop -> cost -> w_d -> downtime
    rem_t = evaluated["env_pass"].to_numpy(bool).copy()
    tech_losses: dict[str, float] = {}
    for name, col in [
        ("tech_depth", "pass_depth"),
        ("tech_wind_structural", "pass_wind"),
        ("tech_road", "pass_road"),
        ("tech_grid", "pass_grid"),
        ("tech_population", "pass_pop"),
        ("tech_cost", "pass_cost"),
    ]:
        ok = evaluated[col].to_numpy(bool)
        fail_here = rem_t & (~ok)
        tech_losses[name] = float(l2[fail_here].sum())
        rem_t = rem_t & ok

    wd = evaluated["w_d"].to_numpy(float)
    f_down = evaluated["wind_downtime_share"].to_numpy(float)
    tech_losses["tech_development_area"] = float((l2[rem_t] * (1.0 - wd[rem_t])).sum())
    tech_losses["tech_wind_downtime"] = float((l2[rem_t] * wd[rem_t] * f_down[rem_t]).sum())

    env_closure = float((l1.sum() - l2.sum()) - sum(env_losses.values()))
    tech_closure = float((l2.sum() - l3.sum()) - sum(tech_losses.values()))
    return {
        "L1_gwh": float(l1.sum()),
        "L2_gwh": float(l2.sum()),
        "L25_gwh": float(evaluated["L25_gwh"].sum()),
        "L3_gwh": float(l3.sum()),
        **env_losses,
        **tech_losses,
        "env_closure_error_gwh": env_closure,
        "tech_closure_error_gwh": tech_closure,
    }


def compute_shapley_losses(
    input_potential: np.ndarray,
    factors: Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Compute exact order-independent Shapley attribution losses per Methods Eq. (10).

    Each factor array in `factors` is a retention multiplier in [0, 1] (boolean gate or
    continuous area/uptime multiplier). Total loss v(F) = sum(input * (1 - prod_{k in F} m_k)).
    """
    g_in = np.asarray(input_potential, dtype=float)
    names = list(factors.keys())
    n = len(names)
    if n == 0 or n > 12:
        raise ValueError(f"Shapley exact solver expects 1..12 factors, got {n}")
    mults = [np.asarray(factors[k], dtype=float) for k in names]

    # Precompute coalition losses v(mask) for all 2^n subsets
    total_in = float(g_in.sum())
    v = np.zeros(1 << n, dtype=float)
    prod = np.zeros((1 << n, len(g_in)), dtype=float)
    prod[0, :] = 1.0
    v[0] = 0.0
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        bit_idx = (lsb.bit_length() - 1)
        prev = mask ^ lsb
        prod[mask] = prod[prev] * mults[bit_idx]
        v[mask] = total_in - float((g_in * prod[mask]).sum())

    fact = [math.factorial(k) for k in range(n + 1)]
    denom = float(fact[n])
    shapley: dict[str, float] = {}
    for k_idx, name in enumerate(names):
        bit = 1 << k_idx
        acc = 0.0
        other_indices = [j for j in range(n) if j != k_idx]
        for r in range(n):
            weight = fact[r] * fact[n - r - 1] / denom
            for subset in itertools.combinations(other_indices, r):
                s_mask = 0
                for j in subset:
                    s_mask |= 1 << j
                acc += weight * (v[s_mask | bit] - v[s_mask])
        shapley[name] = float(acc)
    return shapley


def compute_gini_coefficient(potentials: np.ndarray) -> float:
    """Compute spatial concentration Gini coefficient across all units (retaining zeros) per Methods Eq. (12)."""
    x = np.sort(np.asarray(potentials, dtype=float))
    if (x < 0.0).any() or not np.isfinite(x).all():
        raise ValueError("Potentials for Gini calculation must be finite and non-negative")
    n = len(x)
    total = float(x.sum())
    if n == 0 or total == 0.0:
        return 0.0
    ranks = np.arange(1, n + 1, dtype=float)
    return float(np.sum((2.0 * ranks - n - 1.0) * x) / (n * total))


def compute_continuous_connection_lcoe(
    evaluated: pd.DataFrame,
    road_dist_km: np.ndarray,
    grid_dist_km: np.ndarray,
    has_hydropower: np.ndarray,
    *,
    road_capex_usd_km: float = ROAD_CAPEX_USD_PER_KM,
    grid_capex_usd_km: float = GRID_CAPEX_USD_PER_KM,
    discount_rate: float = CONNECTION_DISCOUNT_RATE,
    lifetime_years: int = PROJECT_LIFETIME_YEARS,
    cutoff_usd_mwh: float = LCOE_MAX_USD_MWH,
) -> pd.DataFrame:
    """Internalize full-distance road and transmission line CapEx continuously into LCOE (Extended Data Table 3)."""
    crf = discount_rate * ((1.0 + discount_rate) ** lifetime_years) / (((1.0 + discount_rate) ** lifetime_years) - 1.0)
    road_d = np.nan_to_num(np.asarray(road_dist_km, dtype=float), nan=999.0)
    grid_d = np.where(np.asarray(has_hydropower, dtype=bool), 0.0, np.nan_to_num(np.asarray(grid_dist_km, dtype=float), nan=999.0))

    l25_mask = evaluated["env_pass"].to_numpy(bool) & evaluated["plant_site_pass"].to_numpy(bool)
    usable_gwh = evaluated["L2_gwh"].to_numpy(float) * evaluated["w_d"].to_numpy(float) * (1.0 - evaluated["wind_downtime_share"].to_numpy(float))
    usable_mwh = np.where(usable_gwh > 0.0, usable_gwh * 1000.0, 1e-9)

    conn_capex_usd = road_d * road_capex_usd_km + grid_d * grid_capex_usd_km
    added_lcoe = (conn_capex_usd * crf) / usable_mwh
    full_lcoe = evaluated["lcoe_usd_mwh"].to_numpy(float) + added_lcoe
    surviving = l25_mask & (full_lcoe <= cutoff_usd_mwh)
    return pd.DataFrame(
        {
            "wb_id": evaluated["wb_id"].to_numpy(),
            "l25_eligible": l25_mask,
            "base_lcoe_usd_mwh": evaluated["lcoe_usd_mwh"].to_numpy(float),
            "added_connection_lcoe_usd_mwh": added_lcoe,
            "continuous_total_lcoe_usd_mwh": full_lcoe,
            "surviving_gwh": np.where(surviving, usable_gwh, 0.0),
        }
    )


def evaluate_multi_rate_network_expansion(
    evaluated: pd.DataFrame,
    df_raw: pd.DataFrame,
    multiples: Sequence[float] = (0.1, 0.5, 1.0, 2.0, 2.5, 3.0, 5.0, 10.0),
    *,
    target_year: int = 2090,
    annual_road_growth_rate: float = 0.0085,
) -> pd.DataFrame:
    """Simulate 0.1x to 10x density-scaled onshore road and grid expansion with two-player Shapley split."""
    road_l = df_raw["road_dist_lower_km"].to_numpy(float)
    road_u = df_raw["road_dist_upper_km"].to_numpy(float)
    grid_l = df_raw["grid_dist_lower_km"].to_numpy(float)
    grid_u = df_raw["grid_dist_upper_km"].to_numpy(float)
    hydro = df_raw["has_hydropower"].to_numpy(bool)
    pop_ok = evaluated["pass_pop"].to_numpy(bool)
    unit_gwh = evaluated["L25_gwh"].to_numpy(float)

    def pass_prob(u: np.ndarray, l: np.ndarray, g: float, threshold: float) -> np.ndarray:
        span = np.maximum(u - l, 1e-9)
        return np.clip((threshold * g - l) / span, 0.0, 1.0)

    p_road0 = pass_prob(road_u, road_l, 1.0, ROAD_MAX_KM)
    p_grid0 = np.where(hydro, 1.0, pass_prob(grid_u, grid_l, 1.0, GRID_MAX_KM))
    r0_gwh = float(evaluated["L3_gwh"].sum())

    def expected_l3(g_road: float, g_grid: float) -> float:
        pr = pass_prob(road_u, road_l, g_road, ROAD_MAX_KM)
        pg = np.where(hydro, 1.0, pass_prob(grid_u, grid_l, g_grid, GRID_MAX_KM))
        delta = (unit_gwh * pop_ok * (pr * pg - p_road0 * p_grid0)).sum()
        return r0_gwh + float(delta)

    rows = []
    for mult in multiples:
        g_road = 1.0 + float(mult) * annual_road_growth_rate * max(target_year - 2020, 0)
        g_grid = (77.1 + float(mult) * 1.0 * max(target_year - 2021, 0)) / 77.1
        l3_both = expected_l3(g_road, g_grid)
        l3_road_only = expected_l3(g_road, 1.0)
        l3_grid_only = expected_l3(1.0, g_grid)
        gain_road = 0.5 * ((l3_road_only - r0_gwh) + (l3_both - l3_grid_only))
        gain_grid = 0.5 * ((l3_grid_only - r0_gwh) + (l3_both - l3_road_only))
        rows.append(
            {
                "multiple": float(mult),
                "target_year": int(target_year),
                "road_density_factor": g_road,
                "grid_density_factor": g_grid,
                "static_L3_gwh": r0_gwh,
                "expanded_L3_gwh": l3_both,
                "cost_viable_L25_gwh": float(unit_gwh.sum()),
                "shapley_road_gain_gwh": gain_road,
                "shapley_grid_gain_gwh": gain_grid,
                "total_unlocked_gain_gwh": l3_both - r0_gwh,
            }
        )
    return pd.DataFrame(rows)
