"""
p2p_scorer.py — Score accounts through the Propensity to Pay model.
Thin wrapper around the P2P feature pipeline + model.
"""

import sys
import importlib.util
import numpy as np
import pandas as pd

from config import P2P_MODEL_VERSION, P2P_SRC_DIR   # unified_scorer config

# ── Load P2P config explicitly to avoid sys.modules['config'] collision ───────
_p2p_config_spec = importlib.util.spec_from_file_location(
    "p2p_config", f"{P2P_SRC_DIR}/config.py"
)
_p2p_config = importlib.util.module_from_spec(_p2p_config_spec)
_p2p_config_spec.loader.exec_module(_p2p_config)
get_risk_tier          = _p2p_config.get_risk_tier
get_recommended_action = _p2p_config.get_recommended_action


def score_accounts(accounts_df: pd.DataFrame, bundle) -> pd.DataFrame:
    """
    Score all accounts through the P2P model.

    Args:
        accounts_df : Raw account-level DataFrame (must contain P2P feature columns).
        bundle      : ModelBundle from artifact_loader.load_all()

    Returns:
        DataFrame with P2P scores appended. Original index preserved.
    """
    if accounts_df.empty:
        print("  [P2P] No accounts to score.")
        return accounts_df.copy()

    print(f"  [P2P] Scoring {len(accounts_df):,} accounts...")

    # ── Feature transform ──────────────────────────────────────────────────────
    X = bundle.p2p_pipeline.transform(accounts_df)

    # ── Score ──────────────────────────────────────────────────────────────────
    propensity_scores = bundle.p2p_model.predict_proba(X)[:, 1]

    # ── Enrich ────────────────────────────────────────────────────────────────
    out = accounts_df.copy()
    out["propensity_score"]    = propensity_scores.round(4)
    out["p2p_risk_tier"]       = [get_risk_tier(s) for s in propensity_scores]
    out["p2p_model_version"]   = P2P_MODEL_VERSION

    # Expected payment = score × balance
    if "self_pay_balance" in out.columns:
        out["p2p_expected_payment"] = (propensity_scores * out["self_pay_balance"]).round(2)
    else:
        out["p2p_expected_payment"] = 0.0

    # Recommended action (P2P config function)
    out["p2p_recommended_action"] = out.apply(
        lambda row: get_recommended_action(row.to_dict()), axis=1
    )

    # Top reasons (pass-through from scored data if present, else placeholder)
    for i in range(1, 4):
        col = f"top_reason_{i}"
        out[f"p2p_top_reason_{i}"] = out[col] if col in out.columns else "—"

    tier_counts = out["p2p_risk_tier"].value_counts()
    print(f"  [P2P] HIGH: {tier_counts.get('HIGH',0):,}  "
          f"MEDIUM: {tier_counts.get('MEDIUM',0):,}  "
          f"LOW: {tier_counts.get('LOW',0):,}  "
          f"DNC: {tier_counts.get('DO_NOT_CONTACT',0):,}")

    return out
