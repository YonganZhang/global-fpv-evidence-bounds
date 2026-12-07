"""Solar radiation transposition and structure-specific floating PV thermal yield module.

Implements plane-of-array (POA) monthly irradiation decomposition (Erbs diffuse fraction
and isotropic water-albedo transposition) together with structure-specific floating PV
heat-loss scenarios (Dorenkamper et al., 2021; Tina et al., 2021; Kjeldstad et al., 2021).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
REPRESENTATIVE_DAY = np.array([17, 47, 75, 105, 135, 162, 198, 228, 258, 288, 318, 344], dtype=int)
SOLAR_CONSTANT_WM2 = 1367.0
WATER_SURFACE_ALBEDO = 0.06
BASE_PERFORMANCE_RATIO = 0.80
TEMP_COEFF_PER_C = -0.0037
STC_TEMP_C = 25.0


@dataclass(frozen=True)
class ThermalScenario:
    """Empirical PVsyst heat-loss formulation for land or floating photovoltaic arrays."""

    name: str
    uc: float
    uv: float
    absorbed_heat_fraction: float
    boundary: str = "air"
    provenance: str = ""


SCENARIOS: dict[str, ThermalScenario] = {
    "faiman_land_reference": ThermalScenario(
        "faiman_land_reference", 25.0, 6.84, 1.0, provenance="Faiman (2008) land-mounted reference"
    ),
    "fpv_closed_large_nl": ThermalScenario(
        "fpv_closed_large_nl",
        25.2,
        3.7,
        0.9 * (1.0 - 0.2),
        provenance="Dorenkamper et al. (2021), closed large footprint, Netherlands (primary baseline)",
    ),
    "fpv_closed_large_sg": ThermalScenario(
        "fpv_closed_large_sg",
        34.8,
        0.8,
        0.9 * (1.0 - 0.2),
        provenance="Dorenkamper et al. (2021), closed large footprint, Singapore",
    ),
    "fpv_closed_medium_sg": ThermalScenario(
        "fpv_closed_medium_sg",
        18.9,
        8.9,
        0.9 * (1.0 - 0.2),
        provenance="Dorenkamper et al. (2021), closed medium footprint, Singapore",
    ),
    "fpv_open_nl": ThermalScenario(
        "fpv_open_nl",
        24.4,
        6.5,
        0.9 * (1.0 - 0.2),
        provenance="Dorenkamper et al. (2021), open tracking system, Netherlands",
    ),
    "fpv_open_sg": ThermalScenario(
        "fpv_open_sg",
        35.3,
        8.9,
        0.9 * (1.0 - 0.2),
        provenance="Dorenkamper et al. (2021), open freestanding system, Singapore",
    ),
    "fpv_open_it": ThermalScenario(
        "fpv_open_it",
        31.9,
        1.5,
        0.9 * (1.0 - 0.2),
        provenance="Tina et al. (2021), open monofacial floating system, Italy",
    ),
    "fpv_water_contact_no": ThermalScenario(
        "fpv_water_contact_no",
        71.0,
        0.0,
        0.9 * (1.0 - 0.2),
        boundary="water",
        provenance="Kjeldstad et al. (2021), membrane in direct thermal contact with water, Norway",
    ),
}
PRIMARY_SCENARIO = "fpv_closed_large_nl"


def scenario_metadata() -> dict[str, dict[str, object]]:
    """Return dictionary representation of all registered FPV thermal configurations."""
    return {name: asdict(spec) for name, spec in SCENARIOS.items()}


def _solar_declination_deg(day_of_year: int) -> float:
    return float(23.45 * np.sin(np.radians(360.0 * (284 + day_of_year) / 365.0)))


def _eccentricity_factor(day_of_year: int) -> float:
    b = 2.0 * np.pi * (day_of_year - 1) / 365.0
    return float(
        1.000110
        + 0.034221 * np.cos(b)
        + 0.001280 * np.sin(b)
        + 0.000719 * np.cos(2.0 * b)
        + 0.000077 * np.sin(2.0 * b)
    )


def _sunset_hour_angle(lat_rad: np.ndarray, dec_rad: float) -> np.ndarray:
    return np.arccos(np.clip(-np.tan(lat_rad) * np.tan(dec_rad), -1.0, 1.0))


def extraterrestrial_daily_kwh_m2(lat_deg: np.ndarray, month: int) -> np.ndarray:
    """Compute daily extraterrestrial horizontal irradiation (kWh m-2 d-1) for month 1..12."""
    lat_rad = np.radians(np.asarray(lat_deg, dtype=float))
    day = int(REPRESENTATIVE_DAY[month - 1])
    dec_rad = np.radians(_solar_declination_deg(day))
    ws = _sunset_hour_angle(lat_rad, dec_rad)
    h0_j_m2 = (
        (24.0 * 3600.0 / np.pi)
        * SOLAR_CONSTANT_WM2
        * _eccentricity_factor(day)
        * (ws * np.sin(lat_rad) * np.sin(dec_rad) + np.cos(lat_rad) * np.cos(dec_rad) * np.sin(ws))
    )
    return np.maximum(h0_j_m2 / 3.6e6, 1e-3)


def erbs_diffuse_fraction(clearness_index: np.ndarray) -> np.ndarray:
    """Decompose horizontal clearness index into diffuse fraction via Erbs correlation."""
    kt = np.clip(np.asarray(clearness_index, dtype=float), 0.0, 1.0)
    kd = np.where(
        kt <= 0.22,
        1.0 - 0.09 * kt,
        np.where(
            kt <= 0.80,
            0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4,
            0.165,
        ),
    )
    return np.clip(kd, 0.0, 1.0)


def monthly_poa_irradiation(
    ghi_wm2: np.ndarray,
    lat_deg: np.ndarray,
    tilt_deg: np.ndarray | None = None,
    month: int = 1,
) -> np.ndarray:
    """Compute monthly plane-of-array irradiation (kWh m-2 month-1) from mean GHI (W m-2).

    Default floating-array tilt follows min(|latitude|, 20 deg) facing the equator.
    """
    if not 1 <= month <= 12:
        raise ValueError(f"Month must lie in 1..12, got {month}")
    ghi = np.maximum(np.asarray(ghi_wm2, dtype=float), 0.0)
    lat = np.asarray(lat_deg, dtype=float)
    tilt = np.minimum(np.abs(lat), 20.0) if tilt_deg is None else np.asarray(tilt_deg, dtype=float)

    daily_ghi_kwh = ghi * 24.0 / 1000.0
    h0_kwh = extraterrestrial_daily_kwh_m2(lat, month)
    kd = erbs_diffuse_fraction(daily_ghi_kwh / h0_kwh)

    lat_rad = np.radians(lat)
    tilt_rad = np.radians(tilt)
    day = int(REPRESENTATIVE_DAY[month - 1])
    dec_rad = np.radians(_solar_declination_deg(day))
    ws = _sunset_hour_angle(lat_rad, dec_rad)
    hemisphere_sign = np.where(lat >= 0.0, 1.0, -1.0)
    eff_lat = lat_rad - hemisphere_sign * tilt_rad
    ws_tilt = _sunset_hour_angle(eff_lat, dec_rad)
    ws_prime = np.minimum(ws, ws_tilt)

    num = ws_prime * np.sin(eff_lat) * np.sin(dec_rad) + np.cos(eff_lat) * np.cos(dec_rad) * np.sin(ws_prime)
    den = ws * np.sin(lat_rad) * np.sin(dec_rad) + np.cos(lat_rad) * np.cos(dec_rad) * np.sin(ws)
    rb = np.ones_like(den, dtype=float)
    valid = den > 1e-6
    rb[valid] = np.clip(num[valid] / den[valid], 0.0, 4.0)

    beam_daily = daily_ghi_kwh * (1.0 - kd) * rb
    diffuse_daily = daily_ghi_kwh * kd * 0.5 * (1.0 + np.cos(tilt_rad))
    reflected_daily = daily_ghi_kwh * WATER_SURFACE_ALBEDO * 0.5 * (1.0 - np.cos(tilt_rad))
    return (beam_daily + diffuse_daily + reflected_daily) * DAYS_IN_MONTH[month - 1]


def cell_temperature(
    poa_wm2: np.ndarray,
    air_temp_c: np.ndarray,
    wind_speed_ms: np.ndarray,
    scenario: str = PRIMARY_SCENARIO,
    *,
    water_temp_c: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate module cell temperature (deg C) under structure-specific FPV cooling."""
    if scenario not in SCENARIOS:
        raise KeyError(f"Unknown thermal scenario: {scenario}")
    spec = SCENARIOS[scenario]
    poa, air, wind = np.broadcast_arrays(
        np.asarray(poa_wm2, dtype=float),
        np.asarray(air_temp_c, dtype=float),
        np.asarray(wind_speed_ms, dtype=float),
    )
    if not (np.isfinite(poa).all() and np.isfinite(air).all() and np.isfinite(wind).all()) or (poa < 0.0).any():
        raise ValueError("Thermal inputs must be finite with non-negative plane-of-array irradiance")
    boundary = air
    if spec.boundary == "water":
        if water_temp_c is None:
            raise ValueError("Water-contact scenario requires an explicit water_temp_c series")
        boundary = np.broadcast_to(np.asarray(water_temp_c, dtype=float), poa.shape)
        if not np.isfinite(boundary).all():
            raise ValueError("Explicit water temperature must be finite")
    return boundary + spec.absorbed_heat_fraction * poa / (spec.uc + spec.uv * np.maximum(wind, 0.0))


def annual_specific_yield(
    poa_monthly_kwh_m2: np.ndarray,
    air_temp_monthly_c: np.ndarray,
    wind_monthly_ms: np.ndarray,
    scenario: str = PRIMARY_SCENARIO,
    *,
    water_temp_monthly_c: np.ndarray | None = None,
) -> np.ndarray:
    """Calculate annual specific PV yield Y_i (kWh kWp-1 yr-1) from 12-month meteorology.

    Applies Methods Eq. (2): PR = 0.80, gamma_T = -0.0037 C-1, with thermal correction
    bounded within [0.75, 1.15].
    """
    poa = np.asarray(poa_monthly_kwh_m2, dtype=float)
    temp = np.asarray(air_temp_monthly_c, dtype=float)
    wind = np.asarray(wind_monthly_ms, dtype=float)
    if poa.ndim != 2 or poa.shape[1] != 12 or poa.shape != temp.shape or poa.shape != wind.shape:
        raise ValueError("Expected aligned (N_waterbodies, 12) monthly arrays")
    mean_poa_wm2 = poa * 1000.0 / (24.0 * DAYS_IN_MONTH[None, :])
    tc = cell_temperature(mean_poa_wm2, temp, wind, scenario=scenario, water_temp_c=water_temp_monthly_c)
    thermal_factor = np.clip(1.0 + TEMP_COEFF_PER_C * (tc - STC_TEMP_C), 0.75, 1.15)
    return (poa * BASE_PERFORMANCE_RATIO * thermal_factor).sum(axis=1)
