"""
data_generator.py — Synthetic data generation for Propensity to Pay.

Key real-world fixes vs. naive generation:
  - Vectorized group sampling (no O(n) Python loops)
  - 18% base rate (realistic for self-pay)
  - Seasonality: deductible resets Jan 1, tax refund season Feb-Apr
  - svi_score replaces raw zip_code (area-level CDC SVI, 0=low vulnerability)
  - plan_type captures HMO/PPO/HDHP cost-share structure
  - prior_contact_attempts / success_rate from dialer data
  - nsa_dispute_flag excludes No Surprises Act disputes
  - is_new_patient cold-start flag
  - payment_plan_active accounts get realistic labels but are excluded from training
"""

import numpy as np
import pandas as pd
from datetime import timedelta

from config import (
    N_PATIENTS, RANDOM_SEED, TARGET_BASE_RATE, TARGET_COL, REFERENCE_DATE,
    INSURANCE_TYPES, EMPLOYMENT_STATUSES, MARITAL_STATUSES, VISIT_TYPES,
    FINANCIAL_CLASSES, GUARANTOR_RELATIONSHIPS, DEPARTMENTS, PLAN_TYPES,
    DEPT_LOGODDS, PAYERS, DENIAL_REASONS,
)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _sample_by_group(rng, values, group_index, prob_matrix, n):
    """
    Vectorized group-conditional sampling.
    group_index: array of ints (0..k-1) indicating which row each record belongs to.
    prob_matrix: (k, len(values)) array of probabilities per group.
    Returns string array of length n.
    """
    result = np.empty(n, dtype=object)
    for grp in range(len(prob_matrix)):
        mask = group_index == grp
        if mask.any():
            result[mask] = rng.choice(values, size=mask.sum(), p=prob_matrix[grp])
    return result


# ─── Epic Table ───────────────────────────────────────────────────────────────

def generate_epic(n: int, rng: np.random.Generator) -> pd.DataFrame:
    ref = pd.Timestamp(REFERENCE_DATE)

    # ── Demographics ──────────────────────────────────────────────────────────
    age = rng.integers(18, 90, size=n)
    marital_status = rng.choice(MARITAL_STATUSES, size=n, p=[0.52, 0.28, 0.14, 0.06])
    guarantor_rel = rng.choice(GUARANTOR_RELATIONSHIPS, size=n, p=[0.62, 0.22, 0.10, 0.06])

    # Dropped: gender (dirty in Epic self-pay, fairness concern)
    # Dropped: language_preference (proxy for national origin, FDCPA exposure)

    # ── Employment — vectorized by age group ──────────────────────────────────
    # age groups: <26, 26-44, 45-64, 65+
    age_grp = np.digitize(age, bins=[26, 45, 65])  # 0,1,2,3
    emp_probs = np.array([
        [0.45, 0.05, 0.00, 0.30, 0.20],  # <26
        [0.65, 0.12, 0.00, 0.15, 0.08],  # 26-44
        [0.60, 0.14, 0.02, 0.12, 0.12],  # 45-64
        [0.10, 0.05, 0.70, 0.05, 0.10],  # 65+
    ])
    emp_status = _sample_by_group(rng, EMPLOYMENT_STATUSES, age_grp, emp_probs, n)

    # ── Financial class — vectorized by employment group ──────────────────────
    emp_idx = np.array([EMPLOYMENT_STATUSES.index(e) for e in emp_status])
    fc_probs = np.array([
        [0.30, 0.40, 0.20, 0.10],  # Employed
        [0.25, 0.35, 0.25, 0.15],  # Self-Employed
        [0.20, 0.35, 0.30, 0.15],  # Retired
        [0.05, 0.15, 0.35, 0.45],  # Unemployed
        [0.10, 0.25, 0.35, 0.30],  # Unknown
    ])
    fin_class = _sample_by_group(rng, FINANCIAL_CLASSES, emp_idx, fc_probs, n)

    # ── Insurance — vectorized by financial class ──────────────────────────────
    fc_idx = np.array([FINANCIAL_CLASSES.index(f) for f in fin_class])
    ins_probs = np.array([
        [0.75, 0.10, 0.03, 0.10, 0.02],  # A (highest income)
        [0.55, 0.15, 0.08, 0.18, 0.04],  # B
        [0.30, 0.15, 0.18, 0.30, 0.07],  # C
        [0.12, 0.12, 0.35, 0.35, 0.06],  # D (lowest income)
    ])
    insurance = _sample_by_group(rng, INSURANCE_TYPES, fc_idx, ins_probs, n)

    has_secondary = np.where(
        insurance == "Commercial",
        rng.random(n) < 0.35,
        rng.random(n) < 0.04,
    ).astype(int)

    # ── Plan type — correlated with insurance type ─────────────────────────────
    # HDHP patients have higher out-of-pocket; Government = Medicare/Medicaid plans
    plan_type = np.where(
        np.isin(insurance, ["Self-Pay", "None"]), "None",
        np.where(
            np.isin(insurance, ["Medicare", "Medicaid"]), "Government",
            _sample_by_group(
                rng,
                ["HMO", "PPO", "HDHP", "EPO"],
                fc_idx,  # richer patients → more PPO/HDHP
                np.array([
                    [0.15, 0.35, 0.35, 0.15],  # A: more HDHP (HSA eligible)
                    [0.25, 0.40, 0.25, 0.10],  # B
                    [0.35, 0.35, 0.20, 0.10],  # C
                    [0.45, 0.30, 0.15, 0.10],  # D: more HMO
                ]),
                n,
            ),
        ),
    )

    # ── SVI score — social vulnerability index (replaces raw zip_code) ─────────
    # CDC SVI: 0 = least vulnerable, 1 = most vulnerable.
    # Correlated with financial class: D → high SVI, A → low SVI.
    svi_base = np.select(
        [fin_class == "A", fin_class == "B", fin_class == "C", fin_class == "D"],
        [rng.uniform(0.0, 0.3, n), rng.uniform(0.2, 0.5, n),
         rng.uniform(0.4, 0.7, n), rng.uniform(0.6, 1.0, n)],
    )
    svi_score = svi_base.clip(0, 1).round(3)

    # ── Visit & Clinical ───────────────────────────────────────────────────────
    visit_type = rng.choice(VISIT_TYPES, size=n, p=[0.45, 0.30, 0.18, 0.07])

    charge_params = {"Outpatient": (7.5, 0.7), "ED": (8.4, 0.8),
                     "Inpatient": (10.1, 0.9), "Observation": (8.0, 0.7)}
    total_charges = np.array([
        np.exp(rng.normal(*charge_params[v])) for v in visit_type
    ]).clip(150, 250_000)

    los_days = np.where(visit_type == "Inpatient", rng.integers(1, 15, n), 0).astype(float)

    department = rng.choice(DEPARTMENTS, size=n)

    # ── Service date and seasonality features ─────────────────────────────────
    days_back = rng.integers(1, 1095, size=n)
    service_dates = np.array([ref - timedelta(days=int(d)) for d in days_back])
    month_of_service = np.array([d.month for d in service_dates])

    # Tax refund season (Feb-Apr): patients receive refunds and pay bills
    is_tax_refund_season = np.isin(month_of_service, [2, 3, 4]).astype(int)

    # Days since Jan 1 of service year: deductibles reset Jan 1.
    # Near Jan 1 = high patient cost (deductible not yet met).
    days_since_deductible_reset = np.array([
        (d - pd.Timestamp(year=d.year, month=1, day=1)).days for d in service_dates
    ])

    # ── Self-pay balance ───────────────────────────────────────────────────────
    # HDHP patients have higher deductibles → higher patient responsibility
    base_insurance_pct = np.select(
        [insurance == "Commercial", insurance == "Medicare",
         insurance == "Medicaid", insurance == "Self-Pay", insurance == "None"],
        [rng.uniform(0.75, 0.92, n), rng.uniform(0.70, 0.85, n),
         rng.uniform(0.85, 0.98, n), np.zeros(n), np.zeros(n)],
        default=0,
    )
    # HDHP reduces insurance coverage by an additional 10-20% until deductible met
    hdhp_penalty = np.where(
        (plan_type == "HDHP") & (days_since_deductible_reset < 120),
        rng.uniform(0.10, 0.20, n),
        0,
    )
    insurance_pct = (base_insurance_pct - hdhp_penalty).clip(0, 0.98)
    self_pay_balance = (total_charges * (1 - insurance_pct)).clip(50, 20_000).round(2)

    # ── Engagement signals ────────────────────────────────────────────────────
    prior_visits = rng.integers(0, 15, size=n)
    is_new_patient = (prior_visits == 0).astype(int)

    portal_enrolled = (
        (rng.random(n) < 0.40) | (prior_visits >= 5)
    ).astype(int)

    bad_debt_history = (rng.random(n) < 0.12).astype(int)
    charity_eligible = (
        (insurance == "Self-Pay") & (rng.random(n) < 0.08)
    ).astype(int)

    # ── Payment plan ──────────────────────────────────────────────────────────
    payment_plan_active = (
        (~bad_debt_history.astype(bool)) & (rng.random(n) < 0.22)
    ).astype(int)
    payment_plan_monthly = np.where(payment_plan_active, rng.uniform(25, 400, n), 0.0).round(2)

    # ── Contact info ──────────────────────────────────────────────────────────
    phone_on_file = (rng.random(n) < 0.88).astype(int)
    email_on_file = (rng.random(n) < 0.65).astype(int)
    fin_counselor = (rng.random(n) < 0.18).astype(int)

    # Prior contact attempts from dialer (correlated with statement_sent_count)
    statements_sent = rng.integers(0, 7, size=n)
    days_since_stmt = rng.integers(0, 180, size=n)
    prior_contact_attempts = (statements_sent * rng.uniform(0.5, 1.5, n)).clip(0, 8).round(0).astype(int)

    # Contact success rate: higher for engaged patients with phone+email
    base_contact_success = (
        0.3
        + 0.3 * phone_on_file
        + 0.2 * email_on_file
        + 0.1 * portal_enrolled
        - 0.2 * bad_debt_history
        + rng.normal(0, 0.1, n)
    ).clip(0, 1)
    prior_contact_success_rate = np.where(
        prior_contact_attempts > 0, base_contact_success, 0.0
    ).round(3)

    # ── NSA dispute flag ──────────────────────────────────────────────────────
    # No Surprises Act (Jan 2022): ~2% of accounts are in active billing dispute.
    # These must be excluded from scoring — cannot collect on disputed bills.
    nsa_dispute_flag = (rng.random(n) < 0.02).astype(int)

    account_ids = [f"ACC-{i:010d}" for i in range(n)]
    patient_ids = [f"PAT-{i:08d}" for i in range(n)]

    return pd.DataFrame({
        "account_id": account_ids,
        "patient_id": patient_ids,
        "age": age,
        "marital_status": marital_status,
        "guarantor_relationship": guarantor_rel,
        "employment_status": emp_status,
        "financial_class": fin_class,
        "insurance_type_primary": insurance,
        "plan_type": plan_type,
        "has_secondary_insurance": has_secondary,
        "svi_score": svi_score,
        "visit_type": visit_type,
        "department": department,
        "total_charges": total_charges.round(2),
        "self_pay_balance": self_pay_balance,
        "los_days": los_days,
        "service_date": service_dates,
        "month_of_service": month_of_service,
        "is_tax_refund_season": is_tax_refund_season,
        "days_since_deductible_reset": days_since_deductible_reset,
        "num_prior_visits_12mo": prior_visits,
        "is_new_patient": is_new_patient,
        "portal_enrolled": portal_enrolled,
        "bad_debt_flag_history": bad_debt_history,
        "charity_care_eligible": charity_eligible,
        "payment_plan_active": payment_plan_active,
        "payment_plan_monthly_amt": payment_plan_monthly,
        "guarantor_phone_on_file": phone_on_file,
        "guarantor_email_on_file": email_on_file,
        "financial_counselor_contacted": fin_counselor,
        "statement_sent_count": statements_sent,
        "days_since_first_statement": days_since_stmt,
        "prior_contact_attempts": prior_contact_attempts,
        "prior_contact_success_rate": prior_contact_success_rate,
        "nsa_dispute_flag": nsa_dispute_flag,
    })


# ─── 835 Table ────────────────────────────────────────────────────────────────

def generate_835(epic_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(epic_df)

    payer_idx = np.where(
        epic_df["insurance_type_primary"].isin(["Self-Pay", "None"]),
        PAYERS.index(("Self-Pay", "SP000")),
        rng.integers(0, len(PAYERS) - 1, size=n),
    )
    selected_payers = [PAYERS[i] for i in payer_idx]

    total_denied = rng.integers(0, 4, size=n)
    resubmission_count = np.where(total_denied > 0, rng.integers(1, 4, size=n), 0)
    denial_reason = np.where(total_denied > 0, rng.choice(DENIAL_REASONS[:-1], size=n), "None")

    claim_payment = epic_df["total_charges"] * rng.uniform(0.0, 0.95, size=n)
    patient_resp = (epic_df["total_charges"] - claim_payment).clip(0)
    deductible = patient_resp * rng.uniform(0.3, 0.7, size=n)
    coinsurance = (patient_resp - deductible) * rng.uniform(0.5, 0.9, size=n)
    copay = (patient_resp - deductible - coinsurance).clip(0)

    return pd.DataFrame({
        "account_id": epic_df["account_id"],
        "payer_name": [p[0] for p in selected_payers],
        "payer_id": [p[1] for p in selected_payers],
        "claim_payment_amount": claim_payment.round(2),
        "patient_responsibility_amount": patient_resp.round(2),
        "deductible_amount": deductible.round(2),
        "coinsurance_amount": coinsurance.round(2),
        "copay_amount": copay.round(2),
        "total_denied_claims_count": total_denied,
        "max_resubmission_count": resubmission_count,
        "denial_reason_primary": denial_reason,
        "pct_claims_paid_first_pass": (total_denied == 0).astype(float),
        "denial_rate": (total_denied / (total_denied + 1)).round(3),
        "avg_patient_responsibility_amount": patient_resp.round(2),
        "deductible_met_flag": (deductible == 0).astype(int),
        "prior_auth_on_file": rng.integers(0, 2, size=n),
        "coordination_of_benefits_flag": epic_df["has_secondary_insurance"],
    })


# ─── Payment History Table ────────────────────────────────────────────────────

def generate_payment_history(
    epic_df: pd.DataFrame,
    latent_propensity: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    n = len(epic_df)

    # New patients have no payment history
    has_history = (
        (rng.random(n) < 0.70) & (~epic_df["is_new_patient"].astype(bool))
    ).astype(bool)

    hist_pay_rate = np.where(
        has_history,
        (latent_propensity * 0.8 + rng.normal(0, 0.1, n)).clip(0, 1),
        np.nan,
    )
    avg_days_to_pay = np.where(
        has_history,
        ((1 - latent_propensity) * 120 + rng.normal(0, 15, n)).clip(0, 730),
        999.0,
    )
    num_prior_payments = np.where(has_history, rng.integers(1, 10, n), 0)
    median_payment_amt = np.where(has_history, rng.uniform(50, 1500, n), 0.0)
    returned_check = (has_history & (rng.random(n) < 0.03)).astype(int)
    autopay = (has_history & (rng.random(n) < 0.25)).astype(int)
    last_pmt_days = np.where(has_history, rng.integers(10, 730, n), 9999)

    return pd.DataFrame({
        "account_id": epic_df["account_id"],
        "has_payment_history": has_history.astype(int),
        "pct_balances_paid_historical": hist_pay_rate,
        "avg_days_to_pay_historical": avg_days_to_pay.round(1),
        "num_prior_payments": num_prior_payments,
        "median_payment_amount_historical": median_payment_amt.round(2),
        "has_returned_check_ever": returned_check,
        "has_ever_used_autopay": autopay,
        "last_payment_days_ago": last_pmt_days,
    })


# ─── Target Variable ──────────────────────────────────────────────────────────

def compute_target(df: pd.DataFrame, rng: np.random.Generator) -> tuple:
    """
    Compute paid_within_90_days using a logistic model.
    Realistic base rate = 18%. Includes seasonality effects.
    Payment plan accounts get realistic labels (plan guarantees payment)
    but are excluded from model training to prevent label leakage.
    """
    logit = np.zeros(len(df))

    # Intercept calibrated for 18% base rate (lower than v1's 29%)
    logit += -1.6

    # Balance (strongest predictor — log scale compresses extremes)
    logit += -0.7 * np.log1p(df["self_pay_balance"].fillna(0)) / np.log1p(5000)

    # Age (inverted-U peaking ~40-55)
    age_norm = (df["age"] - 45) / 20
    logit += -0.35 * (age_norm ** 2)

    # Employment
    logit += df["employment_status"].map({
        "Employed": 0.8, "Self-Employed": 0.5, "Retired": 0.1,
        "Unemployed": -1.2, "Unknown": -0.3,
    }).fillna(0)

    # Insurance type
    logit += df["insurance_type_primary"].map({
        "Commercial": 0.5, "Medicare": 0.2, "Medicaid": -0.5,
        "Self-Pay": -0.9, "None": -1.1,
    }).fillna(0)

    # HDHP plans → higher cost-share → slightly lower propensity
    logit += df["plan_type"].map({
        "HMO": 0.1, "PPO": 0.1, "EPO": 0.05,
        "HDHP": -0.25, "Government": 0.0, "None": 0.0,
    }).fillna(0)

    # Seasonality: tax refund season boosts propensity ~15-20%
    logit += 0.4 * df["is_tax_refund_season"]

    # Early in year: deductible not yet met → patients owe more → lower propensity
    logit += -0.003 * df["days_since_deductible_reset"].clip(0, 90)

    # Payment plan: almost always pays (but excluded from training to prevent leakage)
    logit += 1.1 * df["payment_plan_active"]

    # Portal enrolled
    logit += 0.6 * df["portal_enrolled"]

    # Bad debt history (strongest single predictor)
    logit += -1.8 * df["bad_debt_flag_history"]

    # Historical pay rate (most predictive behavioral feature)
    logit += 2.0 * df["pct_balances_paid_historical"].fillna(0.2)

    # Contact success rate (dialer effectiveness)
    logit += 0.8 * df["prior_contact_success_rate"]

    # New patient: no history → use lower baseline
    logit += -0.3 * df["is_new_patient"]

    # Days since statement
    logit += -0.005 * df["days_since_first_statement"]

    # Returned check
    logit += -1.5 * df["has_returned_check_ever"]

    # Financial counselor contacted → struggling to pay
    logit += -0.4 * df["financial_counselor_contacted"]

    # Department effect
    logit += df["department"].map(DEPT_LOGODDS).fillna(0)

    # Statements sent
    logit += -0.15 * df["statement_sent_count"]

    # SVI: higher vulnerability → lower propensity
    logit += -0.5 * df["svi_score"]

    # Marital status
    logit += 0.3 * (df["marital_status"] == "Married").astype(int)

    # Noise
    logit += rng.normal(0, 0.5, size=len(df))

    # Calibrate intercept to hit target base rate
    for _ in range(10):
        current_rate = _sigmoid(logit).mean()
        logit += (
            np.log(TARGET_BASE_RATE / (1 - TARGET_BASE_RATE))
            - np.log(current_rate / (1 - current_rate))
        )

    final_propensity = _sigmoid(logit)
    return rng.binomial(1, final_propensity), final_propensity


# ─── Main Entry Point ─────────────────────────────────────────────────────────

def generate_all(n: int = N_PATIENTS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    print(f"Generating {n:,} synthetic patient accounts...")

    epic = generate_epic(n, rng)

    # Preliminary latent score to drive payment history correlations
    prelim_latent = _sigmoid(
        -1.6
        + 0.5 * (epic["insurance_type_primary"] == "Commercial").astype(float)
        - 1.8 * epic["bad_debt_flag_history"]
        + 0.6 * epic["portal_enrolled"]
        - 0.5 * epic["svi_score"]
    )

    pay_hist = generate_payment_history(epic, prelim_latent.values, rng)
    df = epic.merge(pay_hist, on="account_id", how="left")

    edi_835 = generate_835(epic, rng)
    df = df.merge(edi_835, on="account_id", how="left")

    labels, propensity_scores = compute_target(df, rng)
    df[TARGET_COL] = labels
    df["_true_propensity"] = propensity_scores

    actual_rate = df[TARGET_COL].mean()
    plan_pct = df["payment_plan_active"].mean()
    dispute_pct = df["nsa_dispute_flag"].mean()
    new_pt_pct = df["is_new_patient"].mean()

    print(f"  Base rate (paid within 90d):  {actual_rate:.1%}  (target: {TARGET_BASE_RATE:.1%})")
    print(f"  On payment plan:              {plan_pct:.1%}  (excluded from training)")
    print(f"  NSA disputes:                 {dispute_pct:.1%}  (excluded from scoring)")
    print(f"  New patients:                 {new_pt_pct:.1%}  (cold start flag active)")
    print(f"  Columns: {len(df.columns)} | Rows: {len(df):,}")

    return df


if __name__ == "__main__":
    df = generate_all()
    out_path = "data/synthetic_training_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")
