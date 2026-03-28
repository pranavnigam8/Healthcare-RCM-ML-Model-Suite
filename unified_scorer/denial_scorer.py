"""
denial_scorer.py — Score claims through the Denial Prediction model.
Thin wrapper around the Denial binary + reason models.
"""

import sys
import importlib.util
import numpy as np
import pandas as pd

from config import DENIAL_MODEL_VERSION, DENIAL_SRC_DIR, HIGH_DENIAL_THRESHOLD  # unified config

# ── Load Denial config explicitly to avoid sys.modules['config'] collision ────
_denial_config_spec = importlib.util.spec_from_file_location(
    "denial_config", f"{DENIAL_SRC_DIR}/config.py"
)
_denial_config = importlib.util.module_from_spec(_denial_config_spec)
_denial_config_spec.loader.exec_module(_denial_config)
get_denial_risk_tier     = _denial_config.get_denial_risk_tier
DENIAL_RISK_THRESHOLDS   = _denial_config.DENIAL_RISK_THRESHOLDS


def score_claims(claims_df: pd.DataFrame, bundle) -> pd.DataFrame:
    """
    Score all claims through the Denial binary + reason models.

    Args:
        claims_df : Raw claim-level DataFrame (must contain Denial feature columns).
        bundle    : ModelBundle from artifact_loader.load_all()

    Returns:
        Claim-level DataFrame with denial scores, tiers, and top 3 reasons appended.
    """
    if claims_df.empty:
        print("  [Denial] No claims to score.")
        return claims_df.copy()

    print(f"  [Denial] Scoring {len(claims_df):,} claims...")

    # ── Binary denial probability ──────────────────────────────────────────────
    X_bin         = bundle.denial_pipeline.transform(claims_df)
    denial_probs  = bundle.denial_model.predict_proba(X_bin)[:, 1]

    # ── Reason model (only for medium+ risk claims — saves compute) ───────────
    medium_plus = denial_probs >= DENIAL_RISK_THRESHOLDS["LOW"]
    n_reason    = medium_plus.sum()

    top_reasons_1 = np.full(len(claims_df), "—", dtype=object)
    top_reasons_2 = np.full(len(claims_df), "—", dtype=object)
    top_reasons_3 = np.full(len(claims_df), "—", dtype=object)
    top_probs_1   = np.zeros(len(claims_df))
    top_probs_2   = np.zeros(len(claims_df))
    top_probs_3   = np.zeros(len(claims_df))

    if n_reason > 0:
        df_medium      = claims_df[medium_plus].copy().reset_index(drop=True)
        df_medium["denied"] = 1   # reason model was trained on denied claims
        X_reason = bundle.denial_reason_pipeline.transform(df_medium)
        reason_preds = bundle.denial_reason.predict_reasons(X_reason, top_k=3)
        idx_medium = np.where(medium_plus)[0]
        for arr_i, claim_i in enumerate(idx_medium):
            top_reasons_1[claim_i] = reason_preds[arr_i][0][0]
            top_probs_1[claim_i]   = reason_preds[arr_i][0][1]
            if len(reason_preds[arr_i]) > 1:
                top_reasons_2[claim_i] = reason_preds[arr_i][1][0]
                top_probs_2[claim_i]   = reason_preds[arr_i][1][1]
            if len(reason_preds[arr_i]) > 2:
                top_reasons_3[claim_i] = reason_preds[arr_i][2][0]
                top_probs_3[claim_i]   = reason_preds[arr_i][2][1]

    # ── Assemble output ────────────────────────────────────────────────────────
    out = claims_df.copy()
    out["denial_probability"]    = denial_probs.round(4)
    out["denial_risk_tier"]      = [get_denial_risk_tier(p) for p in denial_probs]
    out["denial_model_version"]  = DENIAL_MODEL_VERSION
    out["top_denial_reason_1"]   = top_reasons_1
    out["top_denial_prob_1"]     = top_probs_1.round(3)
    out["top_denial_reason_2"]   = top_reasons_2
    out["top_denial_prob_2"]     = top_probs_2.round(3)
    out["top_denial_reason_3"]   = top_reasons_3
    out["top_denial_prob_3"]     = top_probs_3.round(3)

    tier_counts = out["denial_risk_tier"].value_counts()
    print(f"  [Denial] HIGH: {tier_counts.get('HIGH',0):,}  "
          f"MEDIUM: {tier_counts.get('MEDIUM',0):,}  "
          f"LOW: {tier_counts.get('LOW',0):,}  "
          f"CLEAR: {tier_counts.get('CLEAR',0):,}")

    return out
