#!/usr/bin/env python3
"""Order-independent Shapley attribution and Lorenz/Gini spatial concentration analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from src.core.fpv_hierarchy_kernel import compute_gini_coefficient, compute_shapley_losses


def run_attribution_and_concentration(evaluated_df: pd.DataFrame, out_dir: Path) -> dict[str, object]:
    env_shapley = compute_shapley_losses(
        evaluated_df["L1_gwh"].to_numpy(float),
        {
            "climate_ice": evaluated_df["pass_ice"].to_numpy(float),
            "conservation": evaluated_df["pass_protection"].to_numpy(float),
            "water_persistence": (
                evaluated_df["pass_observed_dry"].to_numpy(bool) & evaluated_df["pass_unconfirmed_dry"].to_numpy(bool)
            ).astype(float),
            "water_level": evaluated_df["pass_water_surface"].to_numpy(float),
            "ecological_area": evaluated_df["w_e"].to_numpy(float),
        },
    )
    tech_shapley = compute_shapley_losses(
        evaluated_df["L2_gwh"].to_numpy(float),
        {
            "depth": evaluated_df["pass_depth"].to_numpy(float),
            "wind_structural": evaluated_df["pass_wind"].to_numpy(float),
            "road": evaluated_df["pass_road"].to_numpy(float),
            "grid": evaluated_df["pass_grid"].to_numpy(float),
            "population": evaluated_df["pass_pop"].to_numpy(float),
            "cost": evaluated_df["pass_cost"].to_numpy(float),
            "development_area": evaluated_df["w_d"].to_numpy(float),
            "wind_downtime": 1.0 - evaluated_df["wind_downtime_share"].to_numpy(float),
        },
    )

    gini = {
        "L1_site_gini": round(compute_gini_coefficient(evaluated_df["L1_gwh"].to_numpy(float)), 6),
        "L2_site_gini": round(compute_gini_coefficient(evaluated_df["L2_gwh"].to_numpy(float)), 6),
        "L25_site_gini": round(compute_gini_coefficient(evaluated_df["L25_gwh"].to_numpy(float)), 6),
        "L3_site_gini": round(compute_gini_coefficient(evaluated_df["L3_gwh"].to_numpy(float)), 6),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"stage": "L1_to_L2", "factor": k, "shapley_loss_gwh": v} for k, v in env_shapley.items()] + [
        {"stage": "L2_to_L3", "factor": k, "shapley_loss_gwh": v} for k, v in tech_shapley.items()
    ]
    pd.DataFrame(rows).to_csv(out_dir / "shapley_attribution.csv", index=False)
    report = {"gini_concentration": gini, "env_shapley_gwh": env_shapley, "tech_shapley_gwh": tech_shapley}
    (out_dir / "concentration_and_shapley.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Shapley attribution and Gini concentration.")
    parser.add_argument("--evaluated", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    ev = pd.read_parquet(args.evaluated) if args.evaluated.suffix == ".parquet" else pd.read_csv(args.evaluated)
    report = run_attribution_and_concentration(ev, args.out_dir.resolve())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
