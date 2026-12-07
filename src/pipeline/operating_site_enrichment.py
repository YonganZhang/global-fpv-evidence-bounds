#!/usr/bin/env python3
"""Two-sided Fisher exact enrichment validation of operating inland-water FPV hosts.

Evaluates reservoir host share and near-shore infrastructure colocation (<=20 km road
and <=25 km power grid or hydropower) across verified operating inland-water FPV hosts
relative to the 199,976-waterbody global inventory background (Extended Data Table 3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact


def audit_enrichment(enrichment_csv: Path) -> list[dict[str, object]]:
    df = pd.read_csv(enrichment_csv)
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        k_s = int(row["sample_success"])
        n_s = int(row["sample_n"])
        k_bg = int(row["disjoint_background_success"])
        n_bg = int(row["disjoint_background_n"])
        odds, p_val = fisher_exact([[k_s, n_s - k_s], [k_bg, n_bg - k_bg]], alternative="two-sided")
        records.append(
            {
                "cohort": str(row["cohort"]),
                "metric": str(row["metric"]),
                "sample_hits": f"{k_s}/{n_s}",
                "sample_pct": round(100.0 * k_s / n_s, 2),
                "background_pct": round(float(row["total_background_pct"]), 2),
                "enrichment_fold": round(float(row["fold_vs_full_background"]), 3),
                "odds_ratio": float(odds),
                "fisher_two_sided_p": float(p_val),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify operating FPV site enrichment statistics.")
    parser.add_argument(
        "--enrichment-csv",
        type=Path,
        default=Path("data/aggregates/operating_fpv_enrichment.csv"),
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    records = audit_enrichment(args.enrichment_csv.resolve())
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
