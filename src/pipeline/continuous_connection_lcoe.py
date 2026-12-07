#!/usr/bin/env python3
"""Continuous full-distance road and transmission connection-cost LCOE test.

Replaces binary onshore distance thresholds (10 km road, 25 km power grid, 10 km population
centre) with continuous full-distance connection CapEx internalized into site-level LCOE
(Extended Data Table 3).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.core.fpv_hierarchy_kernel import compute_continuous_connection_lcoe


def evaluate_continuous_cutoffs(
    inventory_df: pd.DataFrame,
    evaluated_df: pd.DataFrame,
    cutoffs: tuple[float, ...] = (75.0, 100.0, 125.0),
) -> pd.DataFrame:
    inv = inventory_df.set_index("wb_id").loc[evaluated_df["wb_id"]].reset_index()
    road_d = inv["road_dist_upper_km"].to_numpy(float)
    grid_d = inv["grid_dist_upper_km"].to_numpy(float)
    hydro = inv["has_hydropower"].to_numpy(bool)
    grid_eff = np.where(hydro, 0.0, np.nan_to_num(grid_d, nan=999.0))
    road_eff = np.nan_to_num(road_d, nan=999.0)
    is_res = inv["wb_type"].str.lower().to_numpy() == "reservoir"

    l25_twh = float(evaluated_df["L25_gwh"].sum() / 1000.0)
    rows = []
    for cutoff in cutoffs:
        cont = compute_continuous_connection_lcoe(evaluated_df, road_eff, grid_d, hydro, cutoff_usd_mwh=cutoff)
        surv_gwh = cont["surviving_gwh"].to_numpy(float)
        surv_mask = surv_gwh > 0.0
        surv_twh = float(surv_gwh.sum() / 1000.0)
        res_share = float(100.0 * surv_gwh[is_res].sum() / max(surv_gwh.sum(), 1e-9))
        near20_share = float(
            100.0 * surv_gwh[(road_eff <= 20.0) & (grid_eff <= 25.0)].sum() / max(surv_gwh.sum(), 1e-9)
        )
        med_add = (
            float(np.median(cont.loc[surv_mask, "added_connection_lcoe_usd_mwh"])) if surv_mask.any() else float("nan")
        )
        rows.append(
            {
                "lcoe_cutoff_usd_mwh": cutoff,
                "baseline_L25_twh_yr": round(l25_twh, 4),
                "surviving_potential_twh_yr": round(surv_twh, 4),
                "removed_by_connection_cost_pct": round(100.0 * (1.0 - surv_twh / max(l25_twh, 1e-9)), 3),
                "reservoir_share_pct": round(res_share, 3),
                "within_20km_road_25km_grid_pct": round(near20_share, 3),
                "median_added_lcoe_usd_mwh": round(med_add, 3),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run continuous full-distance connection-cost LCOE test.")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--evaluated", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    inv = pd.read_parquet(args.inventory) if args.inventory.suffix == ".parquet" else pd.read_csv(args.inventory)
    ev = pd.read_parquet(args.evaluated) if args.evaluated.suffix == ".parquet" else pd.read_csv(args.evaluated)
    res = evaluate_continuous_cutoffs(inv, ev)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_csv, index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
