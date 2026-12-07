"""Offline reconstruction of 199,976 water-body contextual scores and weights.

Rebuilds water-body-level ecological, maintenance, national support/financing, and
provincial implementation offset scores from the frozen entity score table and
199,976-row waterbody-to-entity mapping without invoking any external model API.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .fpv_hierarchy_kernel import contextual_weights_from_scores

SCORE_FIELDS = [
    "ecological_suitability",
    "maintenance_ease",
    "renewable_support",
    "finance_delivery",
    "implementation_offset",
]

FIELD_TO_ENTITY_COL = {
    "ecological_suitability": ("ecology", "ecology_entity_id"),
    "maintenance_ease": ("engineering", "engineering_entity_id"),
    "renewable_support": ("country", "country_entity_id"),
    "finance_delivery": ("country", "country_entity_id"),
    "implementation_offset": ("province", "province_entity_id"),
}


def reconstruct_waterbody_weights(
    llm_dir: Path,
    *,
    alpha: float = 0.5,
    missing_case: str = "restricted",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Rebuild all 199,976 waterbody scores and verify exact match against frozen reference."""
    llm_dir = Path(llm_dir)
    map_parquet = llm_dir / "waterbody_entity_map.parquet"
    map_csv = llm_dir / "waterbody_entity_map.csv"
    if map_parquet.is_file():
        mapping = pd.read_parquet(map_parquet)
    elif map_csv.is_file():
        mapping = pd.read_csv(map_csv)
    else:
        raise FileNotFoundError("Missing waterbody_entity_map.{parquet,csv} in " + str(llm_dir))

    expected_cols = [
        "wb_id",
        "ecology_entity_id",
        "engineering_entity_id",
        "country_entity_id",
        "province_entity_id",
    ]
    if list(mapping.columns) != expected_cols:
        raise ValueError(f"Unexpected mapping columns: {list(mapping.columns)}")
    if len(mapping) != 199_976 or not mapping["wb_id"].is_unique:
        raise ValueError("Mapping must contain 199,976 unique internal waterbody IDs")

    entity_scores = pd.read_csv(llm_dir / "entity_scores.csv")
    primary = entity_scores[entity_scores["role"] == "primary"].copy()

    rebuilt = mapping.copy()
    for field, (dim, map_col) in FIELD_TO_ENTITY_COL.items():
        sub = (
            primary[(primary["dimension"] == dim) & (primary["field"] == field)]
            .groupby("entity_id")["score"]
            .mean()
        )
        rebuilt[field] = rebuilt[map_col].map(sub).astype(float)

    # Verify against frozen waterbody_scores.parquet
    ref = pd.read_parquet(llm_dir / "waterbody_scores.parquet")[expected_cols + SCORE_FIELDS]
    rebuilt_sorted = rebuilt.sort_values("wb_id").reset_index(drop=True)
    ref_sorted = ref.sort_values("wb_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        rebuilt_sorted[expected_cols], ref_sorted[expected_cols], check_dtype=False, check_exact=True
    )
    max_abs_diff = 0.0
    for field in SCORE_FIELDS:
        a = rebuilt_sorted[field].to_numpy(float)
        b = ref_sorted[field].to_numpy(float)
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-15, equal_nan=True)
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.any():
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(a[valid] - b[valid]))))

    w_e, w_d, m_mult = contextual_weights_from_scores(
        rebuilt_sorted[SCORE_FIELDS].to_numpy(float), alpha=alpha, missing_case=missing_case
    )
    rebuilt_sorted["w_e"] = w_e
    rebuilt_sorted["w_d"] = w_d
    rebuilt_sorted["maintenance_multiplier"] = m_mult

    # Cross-check comparison audit pairs & comparison.jsonl
    pairs = pd.read_csv(llm_dir / "audit_pairs.csv")
    comp_jsonl = llm_dir / "comparison.jsonl"
    comp_records_count = sum(1 for _ in comp_jsonl.open("r", encoding="utf-8")) if comp_jsonl.is_file() else 0
    eco_pairs = pairs[pairs["field"] == "ecological_suitability"]["absolute_delta"].dropna()
    eco_mae = float(eco_pairs.mean())

    entities_meta = json.loads((llm_dir / "entities.json").read_text(encoding="utf-8"))
    summary = {
        "waterbodies_reconstructed": int(len(rebuilt_sorted)),
        "distinct_contextual_entities": int(len(entities_meta)),
        "comparison_audit_records": int(comp_records_count),
        "comparison_audit_field_pairs": int(len(pairs)),
        "ecology_cross_model_mae": round(eco_mae, 6),
        "max_score_reconstruction_abs_error": max_abs_diff,
        "mean_ecological_area_weight_w_e": round(float(np.mean(w_e)), 6),
        "mean_development_area_weight_w_d": round(float(np.mean(w_d)), 6),
        "mean_maintenance_multiplier_m": round(float(np.mean(m_mult)), 6),
        "external_api_calls": 0,
    }
    return rebuilt_sorted, summary
