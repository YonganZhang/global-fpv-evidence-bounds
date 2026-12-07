"""Penman-based open-water versus partial-FPV-coverage evaporation saving module.

Implements the Penman energy-balance adaptation of Jin et al. (2023) described in
Methods Section 5.2 (Eq. 15), accounting for open-water evaporation E^free and
partially covered water evaporation E^mix across monthly climatologies.
"""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd

KOPPEN_BASE_RH = {"A": 0.75, "B": 0.35, "C": 0.65, "D": 0.70, "E": 0.75}
MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
WATER_ALBEDO = 0.08
STEFAN_BOLTZMANN_MJ = 4.903e-9
LATENT_HEAT_INTERCEPT = 2.501
LATENT_HEAT_SLOPE = 0.002361
PSYCHROMETRIC_GAMMA_KPA = 0.000665 * 101.325
PANEL_SHADING_EFFICIENCY = 0.70  # net radiation reduction factor under FPV array canopy


def saturation_vapour_pressure_kpa(temp_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens saturation vapour pressure (kPa)."""
    t = np.asarray(temp_c, dtype=float)
    if np.any(t <= -237.2):
        raise ValueError("Temperature falls outside Magnus formula domain")
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def estimate_koppen_relative_humidity(temp_c: np.ndarray, koppen_class: Iterable[str]) -> np.ndarray:
    """Seasonal relative humidity approximation parameterized by main Koppen climate zone."""
    t = np.asarray(temp_c, dtype=float)
    k = pd.Series(koppen_class, dtype="string")
    base = k.map(KOPPEN_BASE_RH).fillna(0.60).to_numpy(float)
    t_mean = float(np.nanmean(t))
    rh = base - 0.05 * ((t - t_mean) / 10.0)
    rh = np.where(k.fillna("").to_numpy(dtype=object) == "B", rh - 0.05, rh)
    return np.clip(rh, 0.10, 0.95)


def clear_sky_extraterrestrial_mj_m2_day(lat_deg: np.ndarray, month: np.ndarray) -> np.ndarray:
    """FAO-56 monthly extraterrestrial solar radiation R_a (MJ m^-2 d^-1) with polar clamping."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    m = np.asarray(month, dtype=float)
    j = m * 31.0 - 15.0
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi / 365.0 * j)
    decl = 0.409 * np.sin(2.0 * np.pi / 365.0 * j - 1.39)
    arg = -np.tan(lat) * np.tan(decl)
    omega = np.arccos(np.clip(arg, -1.0, 1.0))
    omega = np.where(arg >= 1.0, 0.0, omega)
    omega = np.where(arg <= -1.0, np.pi, omega)
    ra = (24.0 * 60.0 / np.pi) * 0.082 * dr * (
        omega * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(omega)
    )
    return np.maximum(ra, 0.0)


def penman_evaporation_mm_day(
    temp_c: np.ndarray,
    wind_2m_ms: np.ndarray,
    net_radiation_mj_m2_day: np.ndarray,
    actual_vapour_pressure_kpa: np.ndarray,
) -> np.ndarray:
    """Evaluate Penman open-water daily evaporation rate (mm d^-1)."""
    t = np.asarray(temp_c, dtype=float)
    u2 = np.maximum(np.asarray(wind_2m_ms, dtype=float), 0.0)
    rn = np.asarray(net_radiation_mj_m2_day, dtype=float)
    ea = np.asarray(actual_vapour_pressure_kpa, dtype=float)

    es = saturation_vapour_pressure_kpa(t)
    delta = 4098.0 * es / ((t + 237.3) ** 2)
    lam = LATENT_HEAT_INTERCEPT - LATENT_HEAT_SLOPE * t
    vpd = np.maximum(es - ea, 0.0)

    rad_term = (delta / (delta + PSYCHROMETRIC_GAMMA_KPA)) * (rn / lam)
    aero_term = (PSYCHROMETRIC_GAMMA_KPA / (delta + PSYCHROMETRIC_GAMMA_KPA)) * (
        6.43 * (1.0 + 0.536 * u2) * vpd / lam
    )
    evap = np.where(t < 0.0, 0.0, rad_term + aero_term)
    return np.maximum(evap, 0.0)


def compute_penman_water_savings(
    monthly_climate: pd.DataFrame,
    waterbodies: pd.DataFrame,
    *,
    rh_perturbation: float = 0.0,
) -> pd.DataFrame:
    """Calculate annual water savings W_{i,L} (million m^3 yr^-1 and km^3 yr^-1) across L1, L2, L3.

    Implements Methods Eq. (15):
      W_{i,L} = (A_i / 10^6) * sum_{m=1}^{12} d_m * [ E^free_{i,m} - (1 - c_{i,L}) * E^mix_{i,m} ]
    where E^mix incorporates reduced net shortwave radiation across the partially covered water body.
    """
    wb = waterbodies.set_index("wb_id")
    df = monthly_climate.copy()
    area = wb.loc[df["wb_id"], "area_km2"].to_numpy(float)
    c_l1 = np.clip(wb.loc[df["wb_id"], "footprint_km2"].to_numpy(float) / np.maximum(area, 1e-9), 0.0, 1.0)
    c_l2 = np.clip(wb.loc[df["wb_id"], "L2_footprint_km2"].to_numpy(float) / np.maximum(area, 1e-9), 0.0, 1.0)
    c_l3 = np.clip(wb.loc[df["wb_id"], "L3_footprint_km2"].to_numpy(float) / np.maximum(area, 1e-9), 0.0, 1.0)

    t = df["temp_c"].to_numpy(float)
    ghi_mj = np.maximum(df["ghi_wm2"].to_numpy(float), 0.0) * 0.0864
    u2 = np.maximum(df["wind_speed_ms"].to_numpy(float), 0.0) * 0.748  # 10 m to 2 m logarithmic wind profile
    lat = df["lat_deg"].to_numpy(float)
    month = df["month"].to_numpy(int)
    days = MONTH_DAYS[month - 1]

    rh = np.clip(estimate_koppen_relative_humidity(t, df["koppen_main"]) + rh_perturbation, 0.05, 0.98)
    es = saturation_vapour_pressure_kpa(t)
    ea = es * rh

    ra = clear_sky_extraterrestrial_mj_m2_day(lat, month)
    rso = np.maximum((0.75 + 2e-5 * 100.0) * ra, 1e-3)
    rel_shortwave = np.clip(ghi_mj / rso, 0.3, 1.0)
    rnl = (
        STEFAN_BOLTZMANN_MJ
        * ((t + 273.16) ** 4)
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0)))
        * (1.35 * rel_shortwave - 0.35)
    )
    rns_free = (1.0 - WATER_ALBEDO) * ghi_mj
    rn_free = np.maximum(rns_free - rnl, 0.0)
    e_free = penman_evaporation_mm_day(t, u2, rn_free, ea)

    df["open_evap_mm"] = e_free * days
    for tier, c_cov in [("L1", c_l1), ("L2", c_l2), ("L3", c_l3)]:
        # Under partial coverage c, mixed-water net shortwave scales by (1 - PANEL_SHADING_EFFICIENCY * c)
        rn_mix = np.maximum(rns_free * (1.0 - PANEL_SHADING_EFFICIENCY * c_cov) - rnl, 0.0)
        e_mix = penman_evaporation_mm_day(t, u2, rn_mix, ea)
        saved_mm = np.maximum(e_free - (1.0 - c_cov) * e_mix, 0.0) * days
        # 1 mm over 1 km^2 = 1,000 m^3 = 1e-6 km^3
        df[f"{tier}_water_saved_km3"] = area * saved_mm * 1e-6

    agg = (
        df.groupby("wb_id", as_index=False)[
            ["open_evap_mm", "L1_water_saved_km3", "L2_water_saved_km3", "L3_water_saved_km3"]
        ]
        .sum()
        .sort_values("wb_id")
    )
    return agg
