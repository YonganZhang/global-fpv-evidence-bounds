#!/usr/bin/env python3
"""Offline CPU smoke test for the three-level floating PV assessment engine.

Executes end-to-end physical-economic potential evaluation (L1, L2, L2.5, L3),
structure-specific floating PV thermal yield calculation, Penman-adapted evaporation
savings, 14-factor stepwise potential-reduction accounting, exact Shapley attribution,
Lorenz/Gini spatial concentration, continuous full-distance connection-cost LCOE,
and 2020s-2090 multi-rate (0.1x-10x) network expansion on a lightweight 120-site
multi-archetype waterbody sample.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Ensure matplotlib runs headlessly on CPU without requiring X11 or writable home cache
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/fpv_mpl_cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

from src.core.fpv_evaporation import compute_penman_water_savings
from src.core.fpv_hierarchy_kernel import (
    compute_continuous_connection_lcoe,
    compute_gini_coefficient,
    compute_lcoe_usd_mwh,
    compute_shapley_losses,
    compute_stepwise_ledger,
    evaluate_multi_rate_network_expansion,
    evaluate_three_level_hierarchy,
)
from src.core.fpv_thermal import DAYS_IN_MONTH, PRIMARY_SCENARIO, annual_specific_yield, monthly_poa_irradiation


def run_smoke_pipeline(data_dir: Path, results_dir: Path) -> dict[str, object]:
    """Run offline CPU smoke test and assert 18 physical and mathematical invariants."""
    sample_dir = data_dir / "smoke_sample"
    wb_df = pd.read_csv(sample_dir / "smoke_waterbodies_120.csv")
    clim_df = pd.read_csv(sample_dir / "smoke_monthly_climate_120x12.csv")
    wacc_df = pd.read_csv(sample_dir / "smoke_country_wacc.csv").set_index("region_code")

    wb_df = wb_df.sort_values("wb_id").reset_index(drop=True)
    wb_df["wacc"] = wb_df["region_code"].map(wacc_df["wacc"]).astype(float)
    wb_df["capex_usd_kwp"] = wb_df["region_code"].map(wacc_df["capex_usd_kwp"]).astype(float)

    # 1. Recompute monthly POA irradiation and annual specific yield Y_i from monthly meteorology
    poa_records = []
    for m in range(1, 13):
        sub = clim_df[clim_df["month"] == m].sort_values("wb_id")
        poa_m = monthly_poa_irradiation(
            sub["ghi_wm2"].to_numpy(float),
            sub["lat_deg"].to_numpy(float),
            month=m,
        )
        poa_records.append(pd.DataFrame({"wb_id": sub["wb_id"].to_numpy(), "month": m, "poa_kwh_m2": poa_m}))
    poa_table = pd.concat(poa_records, ignore_index=True)

    poa_mat = poa_table.pivot(index="wb_id", columns="month", values="poa_kwh_m2").loc[wb_df["wb_id"]].to_numpy(float)
    temp_mat = clim_df.pivot(index="wb_id", columns="month", values="temp_c").loc[wb_df["wb_id"]].to_numpy(float)
    wind_mat = clim_df.pivot(index="wb_id", columns="month", values="wind_speed_ms").loc[wb_df["wb_id"]].to_numpy(float)

    wb_df["specific_yield_kwh_kwp"] = annual_specific_yield(poa_mat, temp_mat, wind_mat, scenario=PRIMARY_SCENARIO)
    land_yield = annual_specific_yield(poa_mat, temp_mat, wind_mat, scenario="faiman_land_reference")

    # 2. Evaluate three-level + cost-viable (L1, L2, L2.5, L3) hierarchy across lower & upper endpoints
    eval_lower = evaluate_three_level_hierarchy(wb_df, endpoint="lower", protection="core", alpha=0.5)
    eval_upper = evaluate_three_level_hierarchy(wb_df, endpoint="upper", protection="core", alpha=0.5)
    eval_cons = evaluate_three_level_hierarchy(wb_df, endpoint="lower", protection="conservative", alpha=0.5)

    # 3. Stepwise 14-factor potential-reduction ledger & exact Shapley attribution
    ledger = compute_stepwise_ledger(eval_lower)
    env_shapley = compute_shapley_losses(
        eval_lower["L1_gwh"].to_numpy(float),
        {
            "climate_ice": eval_lower["pass_ice"].to_numpy(float),
            "conservation": eval_lower["pass_protection"].to_numpy(float),
            "water_persistence": (
                eval_lower["pass_observed_dry"].to_numpy(bool) & eval_lower["pass_unconfirmed_dry"].to_numpy(bool)
            ).astype(float),
            "water_level": eval_lower["pass_water_surface"].to_numpy(float),
            "ecological_area": eval_lower["w_e"].to_numpy(float),
        },
    )
    tech_shapley = compute_shapley_losses(
        eval_lower["L2_gwh"].to_numpy(float),
        {
            "depth": eval_lower["pass_depth"].to_numpy(float),
            "wind_structural": eval_lower["pass_wind"].to_numpy(float),
            "road": eval_lower["pass_road"].to_numpy(float),
            "grid": eval_lower["pass_grid"].to_numpy(float),
            "population": eval_lower["pass_pop"].to_numpy(float),
            "cost": eval_lower["pass_cost"].to_numpy(float),
            "development_area": eval_lower["w_d"].to_numpy(float),
            "wind_downtime": 1.0 - eval_lower["wind_downtime_share"].to_numpy(float),
        },
    )

    # 4. Spatial concentration (Gini), continuous full-distance connection LCOE, & Penman water savings
    gini_l1 = compute_gini_coefficient(eval_lower["L1_gwh"].to_numpy(float))
    gini_l2 = compute_gini_coefficient(eval_lower["L2_gwh"].to_numpy(float))
    gini_l3 = compute_gini_coefficient(eval_lower["L3_gwh"].to_numpy(float))

    cont_lcoe = compute_continuous_connection_lcoe(
        eval_lower,
        wb_df["road_dist_upper_km"].to_numpy(float),
        wb_df["grid_dist_upper_km"].to_numpy(float),
        wb_df["has_hydropower"].to_numpy(bool),
    )

    wb_for_evap = eval_lower[["wb_id", "footprint_km2", "L2_footprint_km2", "L3_footprint_km2"]].merge(
        wb_df[["wb_id", "area_km2"]], on="wb_id"
    )
    evap_df = compute_penman_water_savings(clim_df, wb_for_evap)

    # 5. Multi-rate 2020s-2090 onshore network expansion (0.1x to 10x historical pace)
    expansion_df = evaluate_multi_rate_network_expansion(eval_lower, wb_df)

    # 6. Assert 18 rigorous physical & mathematical invariants
    invariants: dict[str, bool] = {
        "sample_size_120_unique": len(wb_df) == 120 and wb_df["wb_id"].is_unique,
        "monthly_climate_complete_1440": len(clim_df) == 120 * 12 and DAYS_IN_MONTH.sum() == 365.0,
        "footprint_cap_30km2_respected": bool((eval_lower["footprint_km2"] <= 30.0 + 1e-12).all()),
        "fpv_cooling_exceeds_land_reference": bool(float(wb_df["specific_yield_kwh_kwp"].mean()) > float(land_yield.mean())),
        "hierarchy_monotonicity_sitewise": bool(
            (
                (eval_lower["L3_gwh"] <= eval_lower["L25_gwh"] + 1e-12)
                & (eval_lower["L25_gwh"] <= eval_lower["L2_gwh"] + 1e-12)
                & (eval_lower["L2_gwh"] <= eval_lower["L1_gwh"] + 1e-12)
                & (eval_lower["L3_gwh"] >= -1e-12)
            ).all()
        ),
        "upper_endpoint_dominates_lower": bool(
            (eval_upper["L2_gwh"] >= eval_lower["L2_gwh"] - 1e-12).all()
            & (eval_upper["L3_gwh"] >= eval_lower["L3_gwh"] - 1e-12).all()
        ),
        "conservative_protection_not_exceeding_core": bool(
            (eval_cons["L2_gwh"] <= eval_lower["L2_gwh"] + 1e-12).all()
            & (eval_cons["L3_gwh"] <= eval_lower["L3_gwh"] + 1e-12).all()
        ),
        "env_ledger_exact_closure": abs(ledger["env_closure_error_gwh"]) <= 1e-9,
        "tech_ledger_exact_closure": abs(ledger["tech_closure_error_gwh"]) <= 1e-9,
        "env_shapley_exact_additivity": abs(
            sum(env_shapley.values()) - float(eval_lower["L1_gwh"].sum() - eval_lower["L2_gwh"].sum())
        )
        <= 1e-8,
        "tech_shapley_exact_additivity": abs(
            sum(tech_shapley.values()) - float(eval_lower["L2_gwh"].sum() - eval_lower["L3_gwh"].sum())
        )
        <= 1e-8,
        "lcoe_algebraic_benchmark_identity": abs(
            float(compute_lcoe_usd_mwh(np.array([1400.0]), 0.08, capex_usd_kwp=900.0)[0]) - 76.11384428134775
        )
        <= 1e-12,
        "continuous_lcoe_bounded_by_l25": float(cont_lcoe["surviving_gwh"].sum())
        <= float(eval_lower["L25_gwh"].sum()) + 1e-9,
        "evaporation_savings_monotonic": bool(
            (
                (evap_df["L3_water_saved_km3"] <= evap_df["L2_water_saved_km3"] + 1e-12)
                & (evap_df["L2_water_saved_km3"] <= evap_df["L1_water_saved_km3"] + 1e-12)
                & (evap_df["L3_water_saved_km3"] >= -1e-12)
            ).all()
        ),
        "concentration_increases_l1_to_l3": gini_l3 > gini_l1 and 0.0 <= gini_l1 < gini_l3 <= 1.0,
        "reservoir_share_reverses_l1_to_l3": (
            float(eval_lower.loc[eval_lower["wb_type"] == "reservoir", "L3_gwh"].sum() / eval_lower["L3_gwh"].sum())
            > float(eval_lower.loc[eval_lower["wb_type"] == "reservoir", "L1_gwh"].sum() / eval_lower["L1_gwh"].sum())
        ),
        "network_expansion_monotonic_0p1x_to_10x": bool(
            np.all(np.diff(expansion_df["expanded_L3_gwh"].to_numpy(float)) >= -1e-9)
        ),
        "network_shapley_two_player_exact": bool(
            np.allclose(
                expansion_df["shapley_road_gain_gwh"] + expansion_df["shapley_grid_gain_gwh"],
                expansion_df["total_unlocked_gain_gwh"],
                atol=1e-9,
            )
        ),
    }
    invariants = {k: bool(v) for k, v in invariants.items()}
    failed = [k for k, ok in invariants.items() if not ok]
    if failed:
        raise AssertionError(f"Smoke test failed physical/mathematical invariants: {failed}")

    # 7. Write clean output artifacts to results/
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_lower.merge(evap_df, on="wb_id").to_csv(results_dir / "smoke_site_potentials.csv", index=False)

    shapley_rows = [{"stage": "L1_to_L2", "factor": k, "shapley_loss_gwh": v} for k, v in env_shapley.items()] + [
        {"stage": "L2_to_L3", "factor": k, "shapley_loss_gwh": v} for k, v in tech_shapley.items()
    ]
    pd.DataFrame(shapley_rows).to_csv(results_dir / "smoke_shapley_attribution.csv", index=False)
    expansion_df.to_csv(results_dir / "smoke_network_expansion_multiples.csv", index=False)

    # Render clean diagnostic summary plot
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    tiers = ["L1\nTheoretical", "L2\nPractical", "L2.5\nCost-viable", "L3\nEconomic"]
    vals_twh = [
        eval_lower["L1_gwh"].sum() / 1000.0,
        eval_lower["L2_gwh"].sum() / 1000.0,
        eval_lower["L25_gwh"].sum() / 1000.0,
        eval_lower["L3_gwh"].sum() / 1000.0,
    ]
    colors = ["#4C78A8", "#54A24B", "#F58518", "#E45756"]
    axes[0].bar(tiers, vals_twh, color=colors, width=0.58)
    axes[0].set_ylabel("Sample Generation (TWh yr$^{-1}$)")
    axes[0].set_title("a | Stage-by-Stage Potential Hierarchy (Smoke Sample)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].plot(
        expansion_df["multiple"],
        expansion_df["expanded_L3_gwh"] / 1000.0,
        marker="o",
        linewidth=2.0,
        color="#E45756",
        label="Expanded L3 (road + grid)",
    )
    axes[1].axhline(
        eval_lower["L25_gwh"].sum() / 1000.0,
        linestyle="--",
        color="#F58518",
        label="Cost-viable ceiling (L2.5)",
    )
    axes[1].set_xlabel("Network Expansion Pace (x historical baseline)")
    axes[1].set_ylabel("2090 Economic Potential (TWh yr$^{-1}$)")
    axes[1].set_title("b | Multi-Rate Network Unlocking Curve")
    axes[1].legend(frameon=False)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(results_dir / "smoke_diagnostic_overview.png")
    plt.close(fig)

    res_l1_share = float(
        100.0 * eval_lower.loc[eval_lower["wb_type"] == "reservoir", "L1_gwh"].sum() / eval_lower["L1_gwh"].sum()
    )
    res_l3_share = float(
        100.0 * eval_lower.loc[eval_lower["wb_type"] == "reservoir", "L3_gwh"].sum() / eval_lower["L3_gwh"].sum()
    )
    summary = {
        "status": "passed",
        "invariants_checked": len(invariants),
        "invariants_passed": sum(invariants.values()),
        "waterbodies_evaluated": int(len(wb_df)),
        "sample_potentials_twh_yr": {
            "L1_theoretical": round(vals_twh[0], 4),
            "L2_practical_lower": round(vals_twh[1], 4),
            "L2_practical_upper": round(float(eval_upper["L2_gwh"].sum() / 1000.0), 4),
            "L25_cost_viable_lower": round(vals_twh[2], 4),
            "L3_economic_lower": round(vals_twh[3], 4),
            "L3_economic_upper": round(float(eval_upper["L3_gwh"].sum() / 1000.0), 4),
            "access_locked_lower": round(float(eval_lower["locked_access_gwh"].sum() / 1000.0), 4),
        },
        "sample_water_savings_km3_yr": {
            "L1": round(float(evap_df["L1_water_saved_km3"].sum()), 5),
            "L2": round(float(evap_df["L2_water_saved_km3"].sum()), 5),
            "L3": round(float(evap_df["L3_water_saved_km3"].sum()), 5),
        },
        "sample_host_reversal_pct": {
            "reservoir_share_L1_pct": round(res_l1_share, 2),
            "reservoir_share_L3_pct": round(res_l3_share, 2),
        },
        "sample_gini_trajectory": {
            "L1": round(gini_l1, 4),
            "L2": round(gini_l2, 4),
            "L3": round(gini_l3, 4),
        },
        "invariants": invariants,
    }
    (results_dir / "smoke_test_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline CPU smoke test for the three-level FPV model.")
    parser.add_argument("--data-dir", type=Path, default=SCRIPT_DIR.parents[1] / "data")
    parser.add_argument("--results-dir", type=Path, default=SCRIPT_DIR.parents[1] / "results")
    args = parser.parse_args()
    summary = run_smoke_pipeline(args.data_dir.resolve(), args.results_dir.resolve())
    print(
        f"[SMOKE TEST PASSED] {summary['invariants_passed']}/{summary['invariants_checked']} invariants verified "
        f"across {summary['waterbodies_evaluated']} representative water bodies."
    )


if __name__ == "__main__":
    main()
