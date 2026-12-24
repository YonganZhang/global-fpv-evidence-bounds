#!/usr/bin/env python3
"""Parameterized CLI pipeline for evaluating global water-body potential tiers.

Reads user-staged upstream provider tables from `--data-root` (or `$FPV_DATA_ROOT`),
merges offline-reconstructed contextual weights and national empirical WACC/CapEx
parameters, evaluates L1, L2, L2.5, and L3 across lower and upper assessment endpoints,
and exports site-level parquets, 14-factor potential-reduction ledgers, and Penman
water-saving summaries.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from src.pipeline.fig5 import reproduce as reproduce_fig5
from src.core.fpv_evaporation import compute_penman_water_savings
from src.core.fpv_hierarchy_kernel import (
    LANDSCAN_ALLOWANCE_KM,
    compute_stepwise_ledger,
    evaluate_three_level_hierarchy,
)
from src.core.fpv_thermal import PRIMARY_SCENARIO, annual_specific_yield, monthly_poa_irradiation
from src.core.llm_score_reconstructor import reconstruct_waterbody_weights


def run_global_pipeline(data_root: Path, llm_dir: Path, wacc_csv: Path, out_dir: Path, *,
                        pop_allowance_km: float = LANDSCAN_ALLOWANCE_KM) -> dict[str, object]:
    inv_path = data_root / "inventory/waterbodies_199976.parquet"
    clim_path = data_root / "climate/monthly_climatology_199976x12.parquet"
    if not inv_path.is_file() or not clim_path.is_file():
        raise FileNotFoundError(
            "Upstream provider tables not found under --data-root. "
            "See REPRODUCE.md (Tier 3) and DATA_LICENSES.md for upstream acquisition instructions."
        )

    inv = pd.read_parquet(inv_path).sort_values("wb_id").reset_index(drop=True)
    clim = pd.read_parquet(clim_path)

    # 1. Reconstruct 199,976 contextual scores offline
    scores_df, llm_meta = reconstruct_waterbody_weights(llm_dir, alpha=0.5, missing_case="restricted")
    score_map = scores_df.set_index("wb_id")
    inv["score_ecology"] = inv["wb_id"].map(score_map["ecological_suitability"])
    inv["score_maintenance"] = inv["wb_id"].map(score_map["maintenance_ease"])
    inv["score_support"] = inv["wb_id"].map(score_map["renewable_support"])
    inv["score_finance"] = inv["wb_id"].map(score_map["finance_delivery"])
    inv["score_province_offset"] = inv["wb_id"].map(score_map["implementation_offset"])

    # 2. Attach present-day national WACC & CapEx
    costs = pd.read_csv(wacc_csv)
    present_costs = costs[(costs["scenario"] == "present") & (costs["year"] == 2020)].set_index("ISO3")
    inv["wacc"] = inv["country_iso3"].map(present_costs["wacc"]).astype(float)
    inv["capex_usd_kwp"] = inv["country_iso3"].map(present_costs["capex_usd_kwp"]).astype(float)

    # 3. Monthly POA solar transposition & Dorenkamper (2021) floating PV thermal yield
    if "specific_yield_kwh_kwp" not in inv.columns:
        poa_parts = []
        for m in range(1, 13):
            sub = clim[clim["month"] == m].sort_values("wb_id")
            poa_m = monthly_poa_irradiation(sub["ghi_wm2"].to_numpy(float), sub["lat_deg"].to_numpy(float), month=m)
            poa_parts.append(pd.DataFrame({"wb_id": sub["wb_id"].to_numpy(), "month": m, "poa_kwh_m2": poa_m}))
        poa_df = pd.concat(poa_parts, ignore_index=True)
        poa_mat = poa_df.pivot(index="wb_id", columns="month", values="poa_kwh_m2").loc[inv["wb_id"]].to_numpy(float)
        t_mat = clim.pivot(index="wb_id", columns="month", values="temp_c").loc[inv["wb_id"]].to_numpy(float)
        w_mat = clim.pivot(index="wb_id", columns="month", values="wind_speed_ms").loc[inv["wb_id"]].to_numpy(float)
        inv["specific_yield_kwh_kwp"] = annual_specific_yield(poa_mat, t_mat, w_mat, scenario=PRIMARY_SCENARIO)

    # 4. Evaluate hierarchy across protection settings and endpoints
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for protection in ("core", "conservative"):
        for endpoint in ("lower", "upper"):
            ev = evaluate_three_level_hierarchy(inv, endpoint=endpoint, protection=protection, alpha=0.5,
                                                pop_allowance_km=pop_allowance_km)
            tag = f"{protection}_{endpoint}"
            ev.to_parquet(out_dir / f"evaluated_{tag}.parquet", index=False)
            led = compute_stepwise_ledger(ev)
            led["protection"] = protection
            led["endpoint"] = endpoint
            summaries.append(led)
            if protection == "core" and endpoint == "lower":
                wb_evap = ev[["wb_id", "footprint_km2", "L2_footprint_km2", "L3_footprint_km2"]].merge(
                    inv[["wb_id", "area_km2"]], on="wb_id"
                )
                evap = compute_penman_water_savings(clim, wb_evap)
                evap.to_parquet(out_dir / "waterbody_evaporation_savings_core_lower.parquet", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "global_ledger_summary.csv", index=False)
    receipt = {
        "status": "completed",
        "population_allowance_km": pop_allowance_km,
        "evaporation_sites": int(clim.wb_id.nunique()),
        "waterbodies_processed": int(len(inv)),
        "llm_reconstruction": llm_meta,
        "configurations_written": len(summaries),
    }
    (out_dir / "pipeline_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full global three-level FPV potential pipeline.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("FPV_DATA_ROOT", "./upstream_data")),
        help="Directory containing authorized upstream inventory and climate parquets (or set $FPV_DATA_ROOT).",
    )
    parser.add_argument("--pop-allowance-km", type=float, default=LANDSCAN_ALLOWANCE_KM,
                        help="Allowance added to the nominal 10 km LandScan threshold (default 0.95 km).")
    parser.add_argument("--llm-dir", type=Path, default=Path("data/llm_scores"))
    parser.add_argument(
        "--wacc-csv",
        type=Path,
        default=Path("data/aggregates/country_cost_trajectories_wacc_learning.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/full_run"))
    parser.add_argument("--fig5-only", action="store_true", help="Run the offline five-tier delivery check only.")
    parser.add_argument("--aggregates", type=Path, default=Path("data/aggregates"))
    args = parser.parse_args()
    if args.fig5_only:
        print(json.dumps(reproduce_fig5(args.aggregates, args.out_dir / "fig5"), indent=2))
        return
    receipt = run_global_pipeline(
        args.data_root.resolve(),
        args.llm_dir.resolve(),
        args.wacc_csv.resolve(),
        args.out_dir.resolve(),
        pop_allowance_km=args.pop_allowance_km,
    )
    # The 84 future scenarios are separate from the current inventory.
    receipt["fig5"] = reproduce_fig5(args.aggregates, args.out_dir / "fig5")
    (args.out_dir / "pipeline_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
