"""
score.py — Pre-submission claim scoring pipeline.
Loads both models, scores a claims batch, produces actionable pre-billing worklist.
"""

import json
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from config import (
    ARTIFACTS_DIR, DATA_DIR, DENIAL_RISK_THRESHOLDS, DENIAL_REASONS,
    ENCODER_BINARY_PATH, ENCODER_REASON_PATH, MODEL_BINARY_PATH,
    MODEL_REASON_PATH, MODEL_VERSION, PSI_RETRAIN, PSI_WARN,
    REPORTS_DIR, get_denial_risk_tier, get_recommended_action,
)
from feature_engineering import DenialFeaturePipeline

SCORED_DIR = os.path.join(DATA_DIR, "scored")
os.makedirs(SCORED_DIR, exist_ok=True)


def _compute_psi(train_scores: np.ndarray, score_scores: np.ndarray, n_bins: int = 10) -> float:
    bins = np.percentile(train_scores, np.linspace(0, 100, n_bins + 1))
    bins[0] -= 1e-9
    bins[-1] += 1e-9
    expected = np.histogram(train_scores,  bins=bins)[0] / len(train_scores)
    actual   = np.histogram(score_scores,  bins=bins)[0] / len(score_scores)
    expected = np.where(expected == 0, 1e-6, expected)
    actual   = np.where(actual   == 0, 1e-6, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score a batch of pre-submission claims.
    Returns DataFrame with denial probability, tier, top reasons, and action.
    """
    score_date = datetime.now().strftime("%Y-%m-%d")
    print(f"\n── Scoring {len(df):,} claims  ({score_date}) ─────────────────────")

    # ── Load models ──────────────────────────────────────────────────────────
    with open(MODEL_BINARY_PATH,   "rb") as f: binary_model   = pickle.load(f)
    with open(MODEL_REASON_PATH,   "rb") as f: reason_model   = pickle.load(f)
    binary_pipeline = DenialFeaturePipeline.load(ENCODER_BINARY_PATH)
    reason_pipeline = DenialFeaturePipeline.load(ENCODER_REASON_PATH)

    # ── Binary denial probability ─────────────────────────────────────────────
    X_bin          = binary_pipeline.transform(df)
    denial_probs   = binary_model.predict_proba(X_bin)[:, 1]

    # ── Denial reason for HIGH/MEDIUM claims ──────────────────────────────────
    # Only run reason model on claims above LOW threshold (saves compute)
    medium_plus = denial_probs >= DENIAL_RISK_THRESHOLDS["LOW"]
    n_scored_reason = medium_plus.sum()

    top_reasons_1 = np.full(len(df), "—", dtype=object)
    top_reasons_2 = np.full(len(df), "—", dtype=object)
    top_reasons_3 = np.full(len(df), "—", dtype=object)
    top_probs_1   = np.zeros(len(df))
    top_probs_2   = np.zeros(len(df))
    top_probs_3   = np.zeros(len(df))

    if n_scored_reason > 0:
        df_medium = df[medium_plus].copy().reset_index(drop=True)
        # Reason model was trained on denied-only, add dummy denied=1 for transform
        df_medium_feat = df_medium.copy()
        df_medium_feat["denied"] = 1
        X_reason = reason_pipeline.transform(df_medium_feat)
        reason_preds = reason_model.predict_reasons(X_reason, top_k=3)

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

    # ── Tier + action ─────────────────────────────────────────────────────────
    tiers   = [get_denial_risk_tier(p)    for p in denial_probs]
    actions = []
    for i, row in df.iterrows():
        action_row = {
            "denial_probability":          denial_probs[i],
            "top_denial_reason_1":         top_reasons_1[i],
            "auth_required":               row.get("auth_required", 0),
            "auth_obtained":               row.get("auth_obtained", 0),
            "eligibility_verified":        row.get("eligibility_verified", 0),
            "coverage_active":             row.get("coverage_active", 1),
            "timely_filing_risk":          row.get("timely_filing_risk", 0),
            "duplicate_claim_flag":        row.get("duplicate_claim_flag", 0),
            "invalid_modifier_combination":row.get("invalid_modifier_combination", 0),
            "provider_credentialed":       row.get("provider_credentialed", 1),
            "missing_required_field":      row.get("missing_required_field", 0),
        }
        actions.append(get_recommended_action(action_row))

    # ── PSI vs train distribution ─────────────────────────────────────────────
    train_dist_path = os.path.join(ARTIFACTS_DIR, "train_score_distribution.npy")
    psi = 0.0
    if os.path.exists(train_dist_path):
        train_scores = np.load(train_dist_path)
        psi = _compute_psi(train_scores, denial_probs)
        drift_status = "STABLE" if psi < PSI_WARN else ("WARN" if psi < PSI_RETRAIN else "RETRAIN")
        print(f"  PSI: {psi:.4f}  [{drift_status}]")

    # ── Build output ──────────────────────────────────────────────────────────
    scored = df.copy()
    scored["score_date"]            = score_date
    scored["model_version"]         = MODEL_VERSION
    scored["denial_probability"]    = denial_probs.round(4)
    scored["denial_risk_tier"]      = tiers
    scored["recommended_action"]    = actions
    scored["top_denial_reason_1"]   = top_reasons_1
    scored["top_denial_prob_1"]     = top_probs_1.round(3)
    scored["top_denial_reason_2"]   = top_reasons_2
    scored["top_denial_prob_2"]     = top_probs_2.round(3)
    scored["top_denial_reason_3"]   = top_reasons_3
    scored["top_denial_prob_3"]     = top_probs_3.round(3)
    scored["flag_urgent"]           = (
        (denial_probs >= DENIAL_RISK_THRESHOLDS["HIGH"]) |
        (df.get("timely_filing_risk", pd.Series(False, index=df.index)).astype(bool)) |
        (df.get("duplicate_claim_flag", pd.Series(False, index=df.index)).astype(bool))
    ).astype(int)
    scored["priority_rank"] = pd.Series(denial_probs).rank(ascending=False, method="first").astype(int).values

    # Tier counts
    tier_counts = pd.Series(tiers).value_counts()
    pct_high   = (tier_counts.get("HIGH",   0)) / len(df)
    pct_medium = (tier_counts.get("MEDIUM", 0)) / len(df)
    pct_low    = (tier_counts.get("LOW",    0)) / len(df)
    pct_clear  = (tier_counts.get("CLEAR",  0)) / len(df)

    print(f"  HIGH   : {pct_high*100:.1f}%  ({tier_counts.get('HIGH',0):,} claims)")
    print(f"  MEDIUM : {pct_medium*100:.1f}%  ({tier_counts.get('MEDIUM',0):,} claims)")
    print(f"  LOW    : {pct_low*100:.1f}%  ({tier_counts.get('LOW',0):,} claims)")
    print(f"  CLEAR  : {pct_clear*100:.1f}%  ({tier_counts.get('CLEAR',0):,} claims)")

    # ── Monitoring JSON ───────────────────────────────────────────────────────
    monitoring = {
        "score_date":            score_date,
        "model_version":         MODEL_VERSION,
        "n_claims_scored":       len(df),
        "mean_denial_probability": round(float(denial_probs.mean()), 4),
        "pct_high_tier":         round(pct_high,   3),
        "pct_medium_tier":       round(pct_medium, 3),
        "pct_low_tier":          round(pct_low,    3),
        "pct_clear_tier":        round(pct_clear,  3),
        "psi_overall":           round(psi, 6),
        "top_predicted_reasons": (
            pd.Series(top_reasons_1[medium_plus])
            .value_counts(normalize=True).round(3).to_dict()
        ),
        "score_distribution_percentiles": {
            "p10": round(float(np.percentile(denial_probs, 10)), 4),
            "p25": round(float(np.percentile(denial_probs, 25)), 4),
            "p50": round(float(np.percentile(denial_probs, 50)), 4),
            "p75": round(float(np.percentile(denial_probs, 75)), 4),
            "p90": round(float(np.percentile(denial_probs, 90)), 4),
        },
        "urgent_claims": int(scored["flag_urgent"].sum()),
        "drift_alerts":  [] if psi < PSI_WARN else [f"PSI = {psi:.4f} — investigate feature drift"],
    }

    mon_path = os.path.join(SCORED_DIR, f"model_monitoring_{score_date.replace('-','')}.json")
    with open(mon_path, "w") as f:
        json.dump(monitoring, f, indent=2)

    # ── Save scored claims ────────────────────────────────────────────────────
    output_cols = [
        "claim_id", "patient_id", "payer_name", "specialty", "cpt_category",
        "billed_amount", "pos_code", "claim_type", "auth_required", "auth_obtained",
        "auth_gap", "timely_filing_risk", "duplicate_claim_flag", "coverage_active",
        "eligibility_verified", "days_since_service",
        "score_date", "model_version",
        "denial_probability", "denial_risk_tier", "priority_rank", "flag_urgent",
        "recommended_action",
        "top_denial_reason_1", "top_denial_prob_1",
        "top_denial_reason_2", "top_denial_prob_2",
        "top_denial_reason_3", "top_denial_prob_3",
    ]
    output_cols = [c for c in output_cols if c in scored.columns]
    out_path    = os.path.join(SCORED_DIR, f"scored_claims_{score_date.replace('-','')}.csv")
    scored[output_cols].to_csv(out_path, index=False)
    print(f"  Scored claims saved → {out_path}")

    return scored[output_cols]
