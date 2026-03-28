"""
pipeline.py — Unified RCM Scoring Pipeline orchestrator.
Single entry point: run_unified_pipeline(accounts_df, claims_df)

Produces:
  - unified_scored_YYYYMMDD.csv    — combined account + claim scores
  - unified_monitoring_YYYYMMDD.json — merged monitoring metrics
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from config import CELONIS_AUGMENTED_ATTRIBUTES, OUTPUT_DIR, UNIFIED_OUTPUT_COLUMNS
from artifact_loader import load_all
from p2p_scorer import score_accounts
from denial_scorer import score_claims
from aggregator import aggregate_claims
from combined_scorer import compute_combined


def _merge_accounts_claims(scored_accounts: pd.DataFrame,
                            denial_agg: pd.DataFrame) -> pd.DataFrame:
    """LEFT JOIN: every account kept, denial columns null if no claims."""
    if denial_agg.empty:
        return scored_accounts.copy()
    return pd.merge(scored_accounts, denial_agg, on="patient_id", how="left")


def _build_monitoring(unified_df: pd.DataFrame, score_date: str) -> dict:
    n_total        = len(unified_df)
    n_with_claims  = int((unified_df.get("n_claims_scored", 0) > 0).sum())
    n_no_claims    = n_total - n_with_claims
    tier_counts    = unified_df["combined_priority_tier"].value_counts().to_dict()

    return {
        "score_date":             score_date,
        "n_accounts_scored":      n_total,
        "n_accounts_with_claims": n_with_claims,
        "n_accounts_no_claims":   n_no_claims,
        "combined_tier_counts":   tier_counts,
        "total_expected_collections": round(float(unified_df["p2p_expected_payment"].sum()), 2),
        "total_denial_at_risk":       round(float(unified_df.get("denial_at_risk_dollars", pd.Series([0])).sum()), 2),
        "mean_propensity_score":      round(float(unified_df["propensity_score"].mean()), 4),
        "mean_denial_probability":    round(float(unified_df.get("max_denial_probability", pd.Series([0])).mean()), 4),
        "mean_combined_priority":     round(float(unified_df["combined_priority_score"].mean()), 4),
        "pct_high_tier":              round(tier_counts.get("HIGH",   0) / max(n_total, 1), 3),
        "pct_medium_tier":            round(tier_counts.get("MEDIUM", 0) / max(n_total, 1), 3),
        "pct_low_tier":               round(tier_counts.get("LOW",    0) / max(n_total, 1), 3),
        "pct_monitor_tier":           round(tier_counts.get("MONITOR",0) / max(n_total, 1), 3),
    }


def run_unified_pipeline(
    accounts_df: pd.DataFrame,
    claims_df:   pd.DataFrame,
    output_dir:  str  = OUTPUT_DIR,
    score_date:  str  = None,
    verbose:     bool = True,
) -> pd.DataFrame:
    """
    Score all accounts through P2P + all claims through Denial,
    join at patient level, compute combined priority, save output.

    Args:
        accounts_df : Account-level DataFrame with P2P feature columns.
        claims_df   : Claim-level DataFrame with Denial feature columns.
        output_dir  : Directory for output CSV + monitoring JSON.
        score_date  : Override today's date (YYYY-MM-DD) for testing.
        verbose     : Print progress.

    Returns:
        Unified scored DataFrame.
    """
    score_date = score_date or datetime.now().strftime("%Y-%m-%d")
    date_tag   = score_date.replace("-", "")

    print(f"\n{'='*60}")
    print(f"  Unified RCM Scoring Pipeline  |  {score_date}")
    print(f"  Accounts: {len(accounts_df):,}  |  Claims: {len(claims_df):,}")
    print(f"{'='*60}")

    # ── 1. Load artifacts ─────────────────────────────────────────────────────
    print("\n[1/5] Loading model artifacts...")
    bundle = load_all(verbose=verbose)

    # ── 2. Score accounts (P2P) ───────────────────────────────────────────────
    print("\n[2/5] Propensity to Pay scoring...")
    scored_accounts = score_accounts(accounts_df, bundle)

    # ── 3. Score claims (Denial) ──────────────────────────────────────────────
    print("\n[3/5] Denial prediction scoring...")
    scored_claims = score_claims(claims_df, bundle)

    # ── 4. Aggregate claims to patient level + join ───────────────────────────
    print("\n[4/5] Aggregating claim scores → joining to accounts...")
    denial_agg     = aggregate_claims(scored_claims)
    merged_df      = _merge_accounts_claims(scored_accounts, denial_agg)

    # ── 5. Compute combined score + unified action ────────────────────────────
    print("\n[5/5] Computing combined priority scores...")
    unified_df = compute_combined(merged_df, score_date)

    # ── Save outputs ──────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f"unified_scored_{date_tag}.csv")
    unified_df.to_csv(csv_path, index=False)
    print(f"\n  Unified scores saved → {csv_path}")

    # Save Celonis-ready subset (the columns to push as Augmented Attributes)
    celonis_cols = [c for c in CELONIS_AUGMENTED_ATTRIBUTES if c in unified_df.columns]
    celonis_path = os.path.join(output_dir, f"celonis_push_{date_tag}.csv")
    unified_df[celonis_cols].to_csv(celonis_path, index=False)
    print(f"  Celonis push subset saved   → {celonis_path}")

    # Save claim-level scores separately (useful for Celonis claims table)
    claims_path = os.path.join(output_dir, f"scored_claims_{date_tag}.csv")
    scored_claims.to_csv(claims_path, index=False)
    print(f"  Claim-level scores saved    → {claims_path}")

    # Monitoring
    monitoring = _build_monitoring(unified_df, score_date)
    mon_path   = os.path.join(output_dir, f"unified_monitoring_{date_tag}.json")
    with open(mon_path, "w") as f:
        json.dump(monitoring, f, indent=2)
    print(f"  Monitoring saved            → {mon_path}")

    print(f"\n{'='*60}")
    print(f"  ✅ Pipeline complete")
    print(f"     {len(unified_df):,} accounts scored")
    print(f"     Expected collections : ${monitoring['total_expected_collections']:,.0f}")
    print(f"     Denial $ at risk     : ${monitoring['total_denial_at_risk']:,.0f}")
    print(f"{'='*60}\n")

    return unified_df
