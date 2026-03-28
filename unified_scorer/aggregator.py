"""
aggregator.py — Roll claim-level denial scores up to patient level.
Produces one row per patient_id for joining with account-level P2P scores.
"""

import pandas as pd
import numpy as np
from config import HIGH_DENIAL_THRESHOLD


def aggregate_claims(scored_claims: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate claim-level denial scores to patient_id level.

    Returns one row per patient_id with:
      - n_claims_scored          : total claims for this patient
      - max_denial_probability   : worst single-claim risk
      - avg_denial_probability   : mean across all claims
      - n_high_denial_claims     : claims with denial_probability >= threshold
      - denial_at_risk_dollars   : sum(denial_prob * billed_amount)
      - top_denial_reason        : mode of top_denial_reason_1 (most common predicted reason)
      - top_denial_risk_tier     : tier of the worst claim
    """
    if scored_claims.empty or "patient_id" not in scored_claims.columns:
        return pd.DataFrame(columns=[
            "patient_id", "n_claims_scored", "max_denial_probability",
            "avg_denial_probability", "n_high_denial_claims",
            "denial_at_risk_dollars", "top_denial_reason", "top_denial_risk_tier",
        ])

    df = scored_claims.copy()

    # Denial at risk = sum of (probability × billed amount) per patient
    if "billed_amount" in df.columns:
        df["_denial_dollar_risk"] = df["denial_probability"] * df["billed_amount"]
    else:
        df["_denial_dollar_risk"] = df["denial_probability"]

    # Top denial reason = most frequent predicted reason per patient
    def _mode_reason(series: pd.Series) -> str:
        counts = series[series != "—"].value_counts()
        return counts.index[0] if len(counts) > 0 else "—"

    # Top denial tier = tier of max denial probability claim
    def _top_tier(sub_df: pd.DataFrame) -> str:
        idx = sub_df["denial_probability"].idxmax()
        return sub_df.loc[idx, "denial_risk_tier"] if "denial_risk_tier" in sub_df.columns else "CLEAR"

    agg = df.groupby("patient_id").agg(
        n_claims_scored         = ("denial_probability", "count"),
        max_denial_probability  = ("denial_probability", "max"),
        avg_denial_probability  = ("denial_probability", "mean"),
        denial_at_risk_dollars  = ("_denial_dollar_risk", "sum"),
    ).reset_index()

    # High denial claim count
    high_mask = df["denial_probability"] >= HIGH_DENIAL_THRESHOLD
    high_counts = (
        df[high_mask]
        .groupby("patient_id")
        .size()
        .reset_index(name="n_high_denial_claims")
    )
    agg = agg.merge(high_counts, on="patient_id", how="left")
    agg["n_high_denial_claims"] = agg["n_high_denial_claims"].fillna(0).astype(int)

    # Top denial reason (mode)
    if "top_denial_reason_1" in df.columns:
        top_reasons = (
            df.groupby("patient_id")["top_denial_reason_1"]
            .apply(_mode_reason)
            .reset_index(name="top_denial_reason")
        )
        agg = agg.merge(top_reasons, on="patient_id", how="left")
        agg["top_denial_reason"] = agg["top_denial_reason"].fillna("—")
    else:
        agg["top_denial_reason"] = "—"

    # Top denial tier (tier of worst claim)
    if "denial_risk_tier" in df.columns:
        tier_map = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "CLEAR": 0}
        df["_tier_ord"] = df["denial_risk_tier"].map(tier_map).fillna(0)
        top_tier_idx = df.groupby("patient_id")["_tier_ord"].idxmax()
        top_tiers = df.loc[top_tier_idx, ["patient_id", "denial_risk_tier"]].rename(
            columns={"denial_risk_tier": "top_denial_risk_tier"}
        )
        agg = agg.merge(top_tiers, on="patient_id", how="left")
        agg["top_denial_risk_tier"] = agg["top_denial_risk_tier"].fillna("CLEAR")
    else:
        agg["top_denial_risk_tier"] = "CLEAR"

    # Round
    agg["max_denial_probability"]  = agg["max_denial_probability"].round(4)
    agg["avg_denial_probability"]  = agg["avg_denial_probability"].round(4)
    agg["denial_at_risk_dollars"]  = agg["denial_at_risk_dollars"].round(2)

    print(f"  [Aggregator] {len(agg):,} patients with claims  |  "
          f"High-risk patients: {(agg['max_denial_probability'] >= HIGH_DENIAL_THRESHOLD).sum():,}")

    return agg
