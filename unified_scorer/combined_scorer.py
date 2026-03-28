"""
combined_scorer.py — Compute combined priority score, tier, and unified action.
This is the only place the two model outputs are combined.
"""

import numpy as np
import pandas as pd

from config import (
    DENIAL_WEIGHT, P2P_WEIGHT, get_combined_tier, get_unified_action,
    UNIFIED_OUTPUT_COLUMNS,
)


def compute_combined(merged_df: pd.DataFrame, score_date: str) -> pd.DataFrame:
    """
    Takes the LEFT-JOINED account + aggregated denial DataFrame and computes:
      - combined_priority_score  : weighted blend of P2P + (1 - max_denial)
      - combined_priority_tier   : HIGH / MEDIUM / LOW / MONITOR
      - unified_action           : single actionable instruction for ops

    Fills null denial columns (accounts with no claims) with safe defaults.
    """
    df = merged_df.copy()
    df["score_date"] = score_date

    # ── Fill nulls for patients with no claims ────────────────────────────────
    df["n_claims_scored"]         = df.get("n_claims_scored", 0).fillna(0).astype(int)
    df["max_denial_probability"]  = df.get("max_denial_probability", 0.0).fillna(0.0)
    df["avg_denial_probability"]  = df.get("avg_denial_probability", 0.0).fillna(0.0)
    df["n_high_denial_claims"]    = df.get("n_high_denial_claims", 0).fillna(0).astype(int)
    df["denial_at_risk_dollars"]  = df.get("denial_at_risk_dollars", 0.0).fillna(0.0)
    df["top_denial_reason"]       = df.get("top_denial_reason", "No Claims").fillna("No Claims")
    df["top_denial_risk_tier"]    = df.get("top_denial_risk_tier", "CLEAR").fillna("CLEAR")

    # ── Combined priority score ────────────────────────────────────────────────
    # P2P signal: propensity_score (higher = more likely to pay = work this account)
    # Denial signal: (1 - max_denial_probability) (lower denial risk = safer to submit)
    p2p_component    = df["propensity_score"].fillna(0.0)
    denial_component = 1.0 - df["max_denial_probability"].fillna(0.0)

    df["combined_priority_score"] = (
        P2P_WEIGHT * p2p_component + DENIAL_WEIGHT * denial_component
    ).round(4)

    # ── Tier ─────────────────────────────────────────────────────────────────
    df["combined_priority_tier"] = df["combined_priority_score"].apply(get_combined_tier)

    # ── Unified action ────────────────────────────────────────────────────────
    df["unified_action"] = df.apply(
        lambda row: get_unified_action(row.to_dict()), axis=1
    )

    # ── Model versions ────────────────────────────────────────────────────────
    if "p2p_model_version"    not in df.columns: df["p2p_model_version"]    = "hgbt_v1.0"
    if "denial_model_version" not in df.columns: df["denial_model_version"] = "denial_v1.0"

    # ── Select and order output columns ──────────────────────────────────────
    final_cols = [c for c in UNIFIED_OUTPUT_COLUMNS if c in df.columns]
    # Add any extra columns not in schema (don't drop raw features — useful for debugging)
    extra_cols = [c for c in df.columns if c not in final_cols]
    df = df[final_cols + extra_cols]

    # ── Summary ───────────────────────────────────────────────────────────────
    tier_counts = df["combined_priority_tier"].value_counts()
    print(f"  [Combined] HIGH: {tier_counts.get('HIGH',0):,}  "
          f"MEDIUM: {tier_counts.get('MEDIUM',0):,}  "
          f"LOW: {tier_counts.get('LOW',0):,}  "
          f"MONITOR: {tier_counts.get('MONITOR',0):,}")
    print(f"  [Combined] Total expected collections: "
          f"${df['p2p_expected_payment'].sum():,.0f}")
    print(f"  [Combined] Total denial $ at risk:     "
          f"${df['denial_at_risk_dollars'].sum():,.0f}")

    return df
