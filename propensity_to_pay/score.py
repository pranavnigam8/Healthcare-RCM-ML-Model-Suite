"""
score.py — Batch scoring pipeline.

Loads trained model + feature pipeline, scores new accounts, and produces:
  - scored_accounts_YYYYMMDD.csv  (ops team deliverable)
  - model_monitoring_YYYYMMDD.json (drift detection)

Usage:
  python score.py --input data/new_accounts.csv --output data/scored/
  or import score() for programmatic use.
"""

import argparse
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import shap

from config import (
    MODEL_PATH, ARTIFACTS_DIR, TARGET_COL, MODEL_VERSION,
    REFERENCE_DATE, PSI_WARN, PSI_RETRAIN,
    AR_SORT_PRIORITY,
    get_risk_tier, get_recommended_action,
)
from feature_engineering import PropensityFeaturePipeline


# ─── SHAP Reason Codes ────────────────────────────────────────────────────────

FEATURE_READABLE_NAMES = {
    "pct_balances_paid_historical": "Historical payment rate",
    "balance_log": "Account balance (log)",
    "self_pay_balance": "Self-pay balance",
    "bad_debt_flag_history": "Prior bad debt on record",
    "avg_days_to_pay_historical": "Avg days to pay (history)",
    "portal_enrolled": "Patient portal enrolled",
    "days_since_first_statement": "Statement age (days)",
    "employment_status": "Employment status",
    "has_returned_check_ever": "Prior returned check",
    "insurance_type_primary": "Insurance type",
    "plan_type": "Insurance plan type (HMO/PPO/HDHP)",
    "statement_sent_count": "Statements sent",
    "high_engagement_score": "Engagement level",
    "balance_x_bad_debt": "Balance × bad debt history",
    "financial_class": "Financial class",
    "self_pay_pct_of_charges": "Patient share of charges",
    "num_prior_visits_12mo": "Prior visits (12 months)",
    "days_since_service": "Days since service",
    "is_tax_refund_season": "Tax refund season (Feb-Apr)",
    "days_since_deductible_reset": "Days since deductible reset (Jan 1)",
    "prior_contact_success_rate": "Prior contact success rate",
    "prior_contact_attempts": "Prior contact attempts",
    "svi_score": "Area social vulnerability (SVI)",
    "ar_bucket": "AR aging bucket",
    "balance_segment": "Balance tier (Small/Medium/Large)",
    "is_new_patient": "New patient (no prior history)",
}


def get_top_reasons(shap_vals_row: np.ndarray, feature_names: list, n: int = 3):
    """Return top N SHAP features and their direction for a single account."""
    abs_shap = np.abs(shap_vals_row)
    top_idx = np.argsort(abs_shap)[::-1][:n]

    reasons = []
    for idx in top_idx:
        fname = feature_names[idx]
        readable = FEATURE_READABLE_NAMES.get(fname, fname.replace("_", " ").title())
        direction = "INCREASES" if shap_vals_row[idx] > 0 else "DECREASES"
        reasons.append((readable, direction))

    return reasons


# ─── PSI (Population Stability Index) ────────────────────────────────────────

def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    PSI between training score distribution (expected) and current batch (actual).
    < 0.10: stable | 0.10-0.25: monitor | > 0.25: retrain
    """
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    def _bin_counts(arr):
        counts = np.histogram(arr, bins=breakpoints)[0]
        counts = np.where(counts == 0, 0.0001, counts)
        return counts / counts.sum()

    exp_pct = _bin_counts(expected)
    act_pct = _bin_counts(actual)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


# ─── Main Scoring Function ────────────────────────────────────────────────────

def score(
    input_df: pd.DataFrame,
    output_dir: str = None,
    score_date: str = None,
    compute_reasons: bool = True,
) -> pd.DataFrame:
    """
    Score new accounts.

    Args:
        input_df: Raw account dataframe (same schema as training data, no target col)
        output_dir: If set, write CSV + JSON to this directory
        score_date: Override score date (defaults to today)
        compute_reasons: Compute SHAP top-3 reasons per account (slower)

    Returns:
        scored_df: Scored accounts with risk tier and recommended actions
    """
    if score_date is None:
        score_date = datetime.today().strftime("%Y-%m-%d")

    print(f"Loading model from {MODEL_PATH}...")
    calibrated_model = joblib.load(MODEL_PATH)
    pipeline = PropensityFeaturePipeline.load()

    # Drop target if accidentally included
    raw_df = input_df.drop(columns=[TARGET_COL, "_true_propensity", "predicted_proba"],
                           errors="ignore").copy()

    # ── Pre-scoring exclusions ─────────────────────────────────────────────────
    # NSA disputes: cannot collect on disputed bills — route to billing dispute queue
    dispute_queue = raw_df[raw_df["nsa_dispute_flag"] == 1].copy()
    dispute_queue["recommended_action"] = "Billing Dispute Queue - NSA Hold"
    n_disputes = len(dispute_queue)

    # Payment plan accounts: already converting — route to plan management queue
    plan_queue = raw_df[raw_df["payment_plan_active"] == 1].copy()
    plan_queue["recommended_action"] = "Payment Plan Management Queue"
    n_plans = len(plan_queue)

    raw_df = raw_df[
        (raw_df["nsa_dispute_flag"] == 0) & (raw_df["payment_plan_active"] == 0)
    ].copy()
    print(f"  Excluded {n_disputes} NSA disputes → dispute queue")
    print(f"  Excluded {n_plans} payment plans → plan management queue")

    print(f"Transforming {len(raw_df):,} accounts...")
    X = pipeline.transform(raw_df)
    feature_names = pipeline.get_feature_names()

    propensity_scores = calibrated_model.predict_proba(X)[:, 1]

    # Build scored dataframe
    scored = raw_df[["account_id", "patient_id", "self_pay_balance",
                     "payment_plan_active", "charity_care_eligible",
                     "bad_debt_flag_history", "portal_enrolled",
                     "days_since_first_statement"]].copy()

    scored["score_date"] = score_date
    scored["model_version"] = MODEL_VERSION
    scored["propensity_score"] = propensity_scores.round(4)
    scored["risk_tier"] = scored["propensity_score"].apply(get_risk_tier)
    scored["score_decile"] = pd.qcut(
        scored["propensity_score"], q=10, labels=False, duplicates="drop"
    ).apply(lambda x: 10 - int(x))  # 1 = highest

    scored["expected_payment_amount"] = (
        scored["propensity_score"] * scored["self_pay_balance"]
    ).round(2)

    # Priority rank within tier
    scored["priority_rank"] = scored.groupby("risk_tier")["expected_payment_amount"].rank(
        ascending=False, method="first"
    ).astype(int)

    # Operational flags
    scored["flag_payment_plan_candidate"] = (
        (~scored["payment_plan_active"].astype(bool))
        & (scored["self_pay_balance"].between(200, 2000))
    ).astype(int)
    scored["flag_high_value_account"] = (scored["self_pay_balance"] > 3000).astype(int)

    # Recommended action
    scored["recommended_action"] = scored.apply(get_recommended_action, axis=1)

    # SHAP reason codes
    if compute_reasons:
        print("Computing SHAP reason codes...")
        base_model = (
            calibrated_model.base_model
            if hasattr(calibrated_model, "base_model")
            else calibrated_model
        )
        explainer = shap.TreeExplainer(base_model)
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        reasons_list = [get_top_reasons(shap_vals[i], feature_names) for i in range(len(X))]

        for col_n in range(3):
            scored[f"top_reason_{col_n + 1}"] = [r[col_n][0] if col_n < len(r) else "" for r in reasons_list]
            scored[f"top_reason_direction_{col_n + 1}"] = [
                r[col_n][1] if col_n < len(r) else "" for r in reasons_list
            ]

    # ── Ops sort order ────────────────────────────────────────────────────────
    # Real RCM ops sort: AR bucket first (31-60d is sweet spot), then expected
    # payment, then propensity. Not just propensity — collectors need to work
    # accounts that are aged enough to be due but not so old they've gone cold.
    scored["ar_bucket"] = pd.cut(
        scored["days_since_first_statement"],
        bins=[-1, 30, 60, 90, 120, 99999],
        labels=["0-30", "31-60", "61-90", "90-120", "120+"],
    ).astype(str)
    scored["_ar_sort"] = scored["ar_bucket"].map(AR_SORT_PRIORITY).fillna(4)
    tier_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "DO_NOT_CONTACT": 3}
    scored["_tier_sort"] = scored["risk_tier"].map(tier_order)
    scored = scored.sort_values(
        ["_ar_sort", "_tier_sort", "expected_payment_amount"],
        ascending=[True, True, False],
    ).drop(columns=["_ar_sort", "_tier_sort"])

    # ─── Monitoring JSON ──────────────────────────────────────────────────────
    # Load training score distribution for PSI (saved during training)
    train_scores_path = os.path.join(ARTIFACTS_DIR, "train_score_distribution.npy")
    psi_overall = None
    feature_drift_alerts = []

    if os.path.exists(train_scores_path):
        train_scores = np.load(train_scores_path)
        psi_overall = compute_psi(train_scores, propensity_scores)
        if psi_overall >= PSI_RETRAIN:
            feature_drift_alerts.append(f"score_distribution: PSI={psi_overall:.3f} RETRAIN")
        elif psi_overall >= PSI_WARN:
            feature_drift_alerts.append(f"score_distribution: PSI={psi_overall:.3f} WARN")

    percentiles = np.percentile(propensity_scores, [10, 25, 50, 75, 90])
    tier_counts = scored["risk_tier"].value_counts(normalize=True).to_dict()

    monitoring = {
        "score_date": score_date,
        "model_version": MODEL_VERSION,
        "n_accounts_scored": len(scored),
        "mean_propensity_score": float(propensity_scores.mean()),
        "pct_high_tier": float(tier_counts.get("HIGH", 0)),
        "pct_medium_tier": float(tier_counts.get("MEDIUM", 0)),
        "pct_low_tier": float(tier_counts.get("LOW", 0)),
        "pct_dnc_tier": float(tier_counts.get("DO_NOT_CONTACT", 0)),
        "psi_overall": psi_overall,
        "feature_drift_alerts": feature_drift_alerts,
        "expected_collections_dollars": float(scored["expected_payment_amount"].sum()),
        "score_distribution_percentiles": {
            "p10": float(percentiles[0]),
            "p25": float(percentiles[1]),
            "p50": float(percentiles[2]),
            "p75": float(percentiles[3]),
            "p90": float(percentiles[4]),
        },
    }

    print(f"\nScoring summary:")
    print(f"  Accounts scored:  {len(scored):,}")
    print(f"  HIGH tier:        {tier_counts.get('HIGH', 0):.1%}")
    print(f"  MEDIUM tier:      {tier_counts.get('MEDIUM', 0):.1%}")
    print(f"  LOW tier:         {tier_counts.get('LOW', 0):.1%}")
    print(f"  Do Not Contact:   {tier_counts.get('DO_NOT_CONTACT', 0):.1%}")
    print(f"  Expected collections: ${scored['expected_payment_amount'].sum():,.0f}")

    # Save outputs
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        date_str = score_date.replace("-", "")

        csv_path = os.path.join(output_dir, f"scored_accounts_{date_str}.csv")
        scored.to_csv(csv_path, index=False)
        print(f"\nSaved: {csv_path}")

        json_path = os.path.join(output_dir, f"model_monitoring_{date_str}.json")
        with open(json_path, "w") as f:
            json.dump(monitoring, f, indent=2)
        print(f"Saved: {json_path}")

    return scored, monitoring


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score accounts for propensity to pay")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", default="data/scored", help="Output directory")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP reason codes")
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["service_date"])
    scored, monitoring = score(
        df,
        output_dir=args.output,
        compute_reasons=not args.no_shap,
    )
