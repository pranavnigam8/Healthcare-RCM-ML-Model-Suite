"""
Denial Prediction v2
Trained on real Celonis column names from:
  - 835 Remittance (Claim Line Level)
  - Inventory / AR Master (for Financial Class, Insurance info)

MLWB-ready: score_for_mlwb() accepts exact Celonis column names.
"""

import os

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(BASE_DIR, "data")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
REPORT_DIR   = os.path.join(BASE_DIR, "reports")

# ── Celonis Column Name Mappings ─────────────────────────────────────────────
# 835 Remittance (Claim Line Level)
REMIT_RENAME = {
    "PatAcctNum":                "pat_acct_num",
    "Line Charge":               "line_charge",
    "Total Charge":              "total_charge",
    "Denied Charge Amount":      "denied_charge_amount",
    "Remit Line Charge":         "remit_line_charge",
    "Total Approved Amount":     "total_approved_amount",
    "Bill Type":                 "bill_type",
    "Claim Type":                "claim_type",
    "Payor Name":                "payor_name",
    "Rev Code":                  "rev_code",
    "Admit Date":                "admit_date",
    "Discharge Date":            "discharge_date",
    "Claim Number":              "claim_number",
    "Claim Status Type":         "claim_status_type",
    "Remit Line Paid":           "remit_line_paid",
    "Hcpcs Cpt":                 "hcpcs_cpt",
    "Denial Category":           "denial_category",
    "Denial Carc Code":          "denial_carc_code",
    "Denial Rarc Code":          "denial_rarc_code",
    "Remit Calc Coins Amt":      "remit_calc_coins_amt",
    "Remit Calc Copay Amt":      "remit_calc_copay_amt",
    "Remit Medicare Coinsurance":"remit_medicare_coinsurance",
    "Remit Medicare Deductible": "remit_medicare_deductible",
    "Date Of Payor Response":    "date_of_payor_response",
    "Insurance Payment Amount":  "insurance_payment_amount",
    "Patient Responsibility":    "patient_responsibility",
    "Attending Physician Name Id":"attending_physician_name_id",
    "Billing Sequence":          "billing_sequence",
    "Guarantor Id":              "guarantor_id",
    "Pb Charge Etr":             "pb_charge_etr",
    "FileName":                  "file_name",
    "ParentCompanyKey":          "parent_company_key",
    "FileDate":                  "file_date",
}

# AR Master join columns
AR_JOIN_RENAME = {
    "Account Key":       "account_key",
    "Financial Class":   "financial_class",
    "Insurance Name":    "insurance_name",
    "Insurance Level 1": "insurance_level_1",
}

# ── CARC Code → Denial Reason mapping ───────────────────────────────────────
CARC_TO_REASON = {
    "CO-4":   "Coding Error",
    "CO-11":  "Coding Error",
    "CO-97":  "Coding Error",
    "CO-16":  "Missing Information",
    "CO-252": "Missing Information",
    "CO-22":  "Coordination of Benefits",
    "CO-23":  "Coordination of Benefits",
    "CO-29":  "Timely Filing",
    "CO-50":  "Not Covered",
    "CO-96":  "Not Covered",
    "CO-B7":  "Authorization Required",
    "CO-15":  "Authorization Required",
    "CO-167": "Authorization Required",
    "PR-1":   "Patient Responsibility",
    "PR-2":   "Patient Responsibility",
    "PR-3":   "Patient Responsibility",
    "CO-18":  "Duplicate Claim",
    "CO-45":  "Contractual Adjustment",
    "OA-23":  "Coordination of Benefits",
}

DENIAL_REASONS = [
    "Coding Error",
    "Authorization Required",
    "Timely Filing",
    "Not Covered",
    "Missing Information",
    "Duplicate Claim",
    "Coordination of Benefits",
    "Patient Responsibility",
]

TARGET_DENIAL_RATE = 0.12

# ── Payers with realistic denial rates ──────────────────────────────────────
PAYER_DENIAL_RATES = {
    "Medicare":          0.08,
    "Medicaid":          0.14,
    "Aetna":             0.11,
    "BCBS":              0.09,
    "United Healthcare": 0.13,
    "Cigna":             0.12,
    "Humana":            0.15,
    "Tricare":           0.10,
    "Molina":            0.18,
    "Centene":           0.17,
}

# ── Model Features ───────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    # Pre-submission claim characteristics only (no post-decision amounts)
    "total_charge",
    "line_charge",
    "patient_responsibility",       # copay/deductible known pre-submission
    "remit_calc_coins_amt",
    "remit_calc_copay_amt",
    "remit_medicare_coinsurance",
    "remit_medicare_deductible",
    "los",
    "billing_sequence_num",
]

CATEGORICAL_FEATURES = [
    "payor_name",
    "hcpcs_cpt",
    "rev_code",
    "bill_type",
    "claim_type",
    "financial_class",
    "insurance_level_1",
    # claim_status_type EXCLUDED — post-decision, directly leaks target
]

BINARY_FEATURES = [
    "is_medicare",
    "is_inpatient",
    "is_secondary_billing",
    "has_patient_responsibility",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET_BINARY = "denied_flag"
TARGET_REASON = "denial_reason"
CLAIM_ID      = "claim_number"

# ── Training Config ──────────────────────────────────────────────────────────
HGBT_PARAMS = {
    "max_iter": 500,
    "max_depth": 6,
    "min_samples_leaf": 20,
    "learning_rate": 0.05,
    "l2_regularization": 1.0,
    "random_state": 42,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
}
N_SPLITS        = 5
N_OPTUNA_TRIALS = 20
RANDOM_STATE    = 42
TEST_SIZE       = 0.20

# ── Risk Tiers ───────────────────────────────────────────────────────────────
TIER_HIGH   = 0.30
TIER_MEDIUM = 0.12


def get_denial_risk_tier(score: float) -> str:
    if score >= TIER_HIGH:   return "HIGH"
    if score >= TIER_MEDIUM: return "MEDIUM"
    return "LOW"


def get_recommended_action(tier: str, carc_code: str = None,
                            days_since: int = 0) -> str:
    timely_risk = days_since > 90
    if tier == "HIGH" and timely_risk:
        return "HOLD_AND_FIX_URGENT"
    if tier == "HIGH":
        return "FIX_BEFORE_SUBMISSION"
    if tier == "MEDIUM":
        return "CLINICAL_REVIEW"
    return "CLEAR_FOR_SUBMISSION"
