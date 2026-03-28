"""
config.py — All constants, schemas, hyperparameters, and action maps.
Every other module imports from here.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model_hgbt_v1.pkl")
ENCODER_PATH = os.path.join(ARTIFACTS_DIR, "encoder_v1.pkl")
MODEL_VERSION = "hgbt_v1.0"

# ─── Data Generation ──────────────────────────────────────────────────────────
N_PATIENTS = 50_000
RANDOM_SEED = 42
# Real self-pay propensity to pay within 90 days: 12-20% depending on market.
# 18% is realistic for a mixed urban/suburban health system.
TARGET_BASE_RATE = 0.18
TARGET_COL = "paid_within_90_days"
REFERENCE_DATE = "2026-03-28"

# ─── Epic EHR Schema ──────────────────────────────────────────────────────────
INSURANCE_TYPES = ["Commercial", "Medicare", "Medicaid", "Self-Pay", "None"]

# Payment propensity order (used for ordinal encoding)
INSURANCE_ORDINAL_MAP = {
    "None": 0,
    "Medicaid": 1,
    "Self-Pay": 2,
    "Medicare": 3,
    "Commercial": 4,
}

# Plan type within insurance (HDHP patients have higher patient responsibility
# than HMO patients even at the same insurance type)
PLAN_TYPES = ["HMO", "PPO", "HDHP", "EPO", "Government", "None"]

EMPLOYMENT_STATUSES = ["Employed", "Self-Employed", "Retired", "Unemployed", "Unknown"]
MARITAL_STATUSES = ["Married", "Single", "Divorced", "Widowed"]
VISIT_TYPES = ["Outpatient", "ED", "Inpatient", "Observation"]
FINANCIAL_CLASSES = ["A", "B", "C", "D"]  # A=highest income, D=lowest
GUARANTOR_RELATIONSHIPS = ["Self", "Spouse", "Parent", "Other"]

DEPARTMENTS = [
    "Emergency", "Orthopedics", "Cardiology", "OB-GYN", "Primary Care",
    "Oncology", "Neurology", "Gastroenterology", "Pulmonology", "Urology",
    "Radiology", "Surgery", "Psychiatry", "Pediatrics", "Internal Medicine",
]

DEPT_LOGODDS = {
    "Emergency": -0.4,
    "Oncology": -0.3,
    "Psychiatry": -0.35,
    "Orthopedics": 0.2,
    "OB-GYN": 0.15,
    "Primary Care": 0.25,
    "Cardiology": 0.05,
    "Surgery": 0.1,
    "Radiology": 0.3,
    "Neurology": -0.1,
    "Gastroenterology": 0.0,
    "Pulmonology": -0.15,
    "Urology": 0.2,
    "Pediatrics": 0.1,
    "Internal Medicine": 0.0,
}

# AR bucket ordinal: propensity decreases as AR ages.
# 31-60 days is the operational sweet spot (used for sort priority in score.py).
AR_BUCKET_ORDINAL_MAP = {
    "0-30": 4,
    "31-60": 3,
    "61-90": 2,
    "90-120": 1,
    "120+": 0,
}

# Collections strategy differs by balance tier
BALANCE_SEGMENT_MAP = {"Small": 2, "Medium": 1, "Large": 0}

# ─── 835 EDI Schema ───────────────────────────────────────────────────────────
PAYERS = [
    ("UHC", "87726"), ("Aetna", "60054"), ("BCBS", "00910"),
    ("Cigna", "62308"), ("Humana", "61101"), ("CVS-Aetna", "60054"),
    ("CMS-Medicare", "00040"), ("Medicaid-State", "77013"),
    ("Molina", "38217"), ("Centene", "68069"), ("Kaiser", "94135"),
    ("Anthem", "00120"), ("WellCare", "59355"), ("AmeriHealth", "23228"),
    ("TRICARE", "99726"), ("Self-Pay", "SP000"),
]

CLAIM_STATUS_CODES = {1: "Processed", 2: "Pended", 3: "Denied", 22: "Reversal"}

DENIAL_REASONS = [
    "Authorization", "Eligibility", "Timely Filing",
    "Duplicate", "Medical Necessity", "Coding Error", "None",
]

# ─── Feature Engineering ──────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "age",
    "los_days",
    "num_prior_visits_12mo",
    "statement_sent_count",
    "days_since_first_statement",
    "days_since_service",
    "self_pay_balance",
    "total_charges",
    "self_pay_pct_of_charges",
    "balance_log",
    "monthly_plan_coverage_ratio",
    "statements_per_week",
    # Seasonality — deductibles reset Jan 1, tax refunds arrive Feb-Apr
    "month_of_service",
    "days_since_deductible_reset",
    # Contact effectiveness (dialer data)
    "prior_contact_attempts",
    "prior_contact_success_rate",
    # Area-level social vulnerability (replaces zip_code)
    "svi_score",
    # 835 aggregates
    "total_denied_claims_count",
    "denial_rate",
    "max_resubmission_count",
    "pct_claims_paid_first_pass",
    "avg_patient_responsibility_amount",
    # Payment history aggregates
    "num_prior_payments",
    "avg_days_to_pay_historical",
    "median_payment_amount_historical",
    "pct_balances_paid_historical",
    "last_payment_days_ago",
    # Interaction features
    "balance_x_bad_debt",
    "employed_x_portal",
    "plan_x_balance",
    "high_engagement_score",
]

BINARY_FEATURES = [
    "has_secondary_insurance",
    "charity_care_eligible",
    "guarantor_phone_on_file",
    "guarantor_email_on_file",
    "portal_enrolled",
    "bad_debt_flag_history",
    "financial_counselor_contacted",
    "has_returned_check_ever",
    "has_ever_used_autopay",
    "has_payment_history",
    "has_phone_and_email",
    "is_contactable",
    "deductible_met_flag",
    "prior_auth_on_file",
    "coordination_of_benefits_flag",
    "repeat_ed_user",
    "flag_no_pay_history",
    # Seasonality
    "is_tax_refund_season",   # service month Feb-Apr: deductible reset + refunds
    # Patient status
    "is_new_patient",          # no prior history → cold start
]
# NOTE: payment_plan_active is excluded from model features.
# Accounts on payment plans are excluded from training entirely (label leakage).
# NOTE: nsa_dispute_flag accounts are excluded from scoring (can't collect on disputed bills).

ORDINAL_FEATURES = [
    "insurance_type_primary",  # INSURANCE_ORDINAL_MAP
    "financial_class",         # A=3, B=2, C=1, D=0
    "ar_bucket",               # AR_BUCKET_ORDINAL_MAP (derived in feature_engineering)
    "balance_segment",         # BALANCE_SEGMENT_MAP (derived in feature_engineering)
]

TARGET_ENCODE_FEATURES = [
    "employment_status",
    "department",
]

OHE_FEATURES = [
    "visit_type",
    "marital_status",
    "guarantor_relationship",
    "plan_type",               # HMO/PPO/HDHP/EPO — captures patient cost-share structure
]

# Removed: drg_chapter, icd10_chapter — not available at billing time for outpatient;
# adds no lift over balance + visit_type in practice.
FREQ_ENCODE_FEATURES: list = []

# Removed from model features (fairness / availability):
# - gender: dirty in Epic self-pay pop, fairness concern
# - language_preference: proxy for national origin, FDCPA exposure
# - zip_code: proxies race/ethnicity; replaced by svi_score

ALL_FEATURES = (
    NUMERIC_FEATURES
    + BINARY_FEATURES
    + ORDINAL_FEATURES
    + TARGET_ENCODE_FEATURES
    + OHE_FEATURES
)

# ─── Model Hyperparameters ────────────────────────────────────────────────────
# Using sklearn HistGradientBoostingClassifier — same histogram-based algorithm
# as LightGBM/XGBoost but pure Cython, no libomp system dependency on macOS.
HGBT_BASE_PARAMS = {
    "max_iter": 500,
    "max_leaf_nodes": 63,       # ~equivalent to num_leaves
    "learning_rate": 0.05,
    "min_samples_leaf": 50,     # ~equivalent to min_child_samples
    "l2_regularization": 1.0,
    "class_weight": "balanced", # handles 18% base rate automatically
    "early_stopping": True,     # internal val split for stopping
    "n_iter_no_change": 50,
    "validation_fraction": 0.1,
    "random_state": RANDOM_SEED,
    "verbose": 0,
}

# 20 trials is sufficient for tabular RCM data at typical health system scale.
OPTUNA_N_TRIALS = 20
EARLY_STOPPING_ROUNDS = 50
N_CV_FOLDS = 5

# ─── Scoring & Risk Tiers ─────────────────────────────────────────────────────
# Recalibrated for 18% base rate.
# HIGH = >2x base rate, MEDIUM = ~base rate, LOW = half base rate.
RISK_TIER_THRESHOLDS = {
    "HIGH": 0.40,
    "MEDIUM": 0.20,
    "LOW": 0.10,
}

# AR bucket priority for ops sort order (31-60d is the sweet spot).
# Different from propensity ordinal — this is the ops team's working priority.
AR_SORT_PRIORITY = {"31-60": 0, "61-90": 1, "0-30": 2, "90-120": 3, "120+": 4}


def get_risk_tier(score: float) -> str:
    if score >= RISK_TIER_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif score >= RISK_TIER_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    elif score >= RISK_TIER_THRESHOLDS["LOW"]:
        return "LOW"
    return "DO_NOT_CONTACT"


def get_recommended_action(row) -> str:
    score = row["propensity_score"]
    balance = row["self_pay_balance"]
    charity = row.get("charity_care_eligible", False)
    plan_candidate = row.get("flag_payment_plan_candidate", False)
    portal = row.get("portal_enrolled", False)
    bad_debt = row.get("bad_debt_flag_history", False)
    new_patient = row.get("is_new_patient", False)

    if charity:
        return "Route to Financial Counseling"
    if new_patient and score >= 0.40:
        return "New Patient Outreach - Establish Payment"
    if score >= 0.40 and balance > 3000:
        return "Priority Personal Outreach - High Value"
    if score >= 0.40 and plan_candidate:
        return "Offer Payment Plan - High Propensity"
    if score >= 0.40:
        return "Direct Outreach - Phone/Email"
    if score >= 0.20 and portal:
        return "Digital Nudge - Portal Message"
    if score >= 0.20:
        return "Automated Outreach - Dialer Queue"
    if score >= 0.10:
        return "Paper Statement Only"
    if score < 0.10 and bad_debt:
        return "Collections Agency Review Queue"
    return "Hold - Low Priority"


# ─── Evaluation Thresholds ────────────────────────────────────────────────────
MIN_AUC = 0.70
TARGET_AUC = 0.78
MIN_KS = 0.35
TARGET_KS = 0.45
MAX_BRIER = 0.20
PSI_WARN = 0.10
PSI_RETRAIN = 0.25
