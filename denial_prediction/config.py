"""
config.py — Denial Prediction Model
All constants, schemas, hyperparameters, and action maps.
Pre-submission scoring: claim is scored BEFORE it is sent to the payer.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
REPORTS_DIR   = os.path.join(BASE_DIR, "reports")

for d in [DATA_DIR, ARTIFACTS_DIR, REPORTS_DIR, os.path.join(REPORTS_DIR, "plots")]:
    os.makedirs(d, exist_ok=True)

MODEL_BINARY_PATH  = os.path.join(ARTIFACTS_DIR, "model_denial_binary_v1.pkl")
MODEL_REASON_PATH  = os.path.join(ARTIFACTS_DIR, "model_denial_reason_v1.pkl")
ENCODER_BINARY_PATH = os.path.join(ARTIFACTS_DIR, "encoder_denial_binary_v1.pkl")
ENCODER_REASON_PATH = os.path.join(ARTIFACTS_DIR, "encoder_denial_reason_v1.pkl")
MODEL_VERSION       = "denial_v1.0"

# ── Data Generation ────────────────────────────────────────────────────────────
N_CLAIMS           = 50_000
RANDOM_SEED        = 42
TARGET_DENIAL_RATE = 0.12   # realistic mixed-payer market denial rate
TARGET_COL         = "denied"
DENIAL_REASON_COL  = "denial_reason"
REFERENCE_DATE     = "2026-03-28"

# ── Payers: (name, payer_id, baseline_denial_rate, market_share) ───────────────
# Denial rates sourced from MGMA/Crowe RCM benchmarks
PAYERS = [
    ("UHC",           "87726", 0.13, 0.18),
    ("Aetna",         "60054", 0.11, 0.12),
    ("BCBS",          "00910", 0.08, 0.15),
    ("Cigna",         "62308", 0.12, 0.10),
    ("Humana",        "61101", 0.10, 0.08),
    ("CMS-Medicare",  "00040", 0.05, 0.14),
    ("Medicaid-State","77013", 0.22, 0.10),
    ("Molina",        "38217", 0.25, 0.04),
    ("Centene",       "68069", 0.24, 0.04),
    ("Kaiser",        "94135", 0.07, 0.03),
    ("Anthem",        "00120", 0.10, 0.05),
    ("WellCare",      "59355", 0.21, 0.03),
    ("TRICARE",       "99726", 0.06, 0.02),
    ("AmeriHealth",   "23228", 0.14, 0.02),
]

# ── CARC-based denial reason categories ───────────────────────────────────────
# Maps to real Claim Adjustment Reason Codes (CARCs) used in 835 remittance
DENIAL_REASONS = [
    "Authorization",       # CARC 4, 197 — auth not obtained / not on file
    "Eligibility",         # CARC 27, 96 — not eligible on date of service
    "Coding Error",        # CARC 4, 16, 97, 236 — modifier/bundling/unbundling
    "Medical Necessity",   # CARC 50, 167 — not medically necessary
    "Timely Filing",       # CARC 29 — filed past payer timely limit
    "Duplicate",           # CARC 18 — exact or near-duplicate of prior claim
    "Missing Information", # CARC 16 — claim incomplete, info required
    "Not Covered",         # CARC 96 — benefit exclusion, cosmetic, experimental
]

# Prior weights from industry denial reason benchmarks (HFMA / Waystar reports)
DENIAL_REASON_BASE_WEIGHTS = [0.27, 0.18, 0.16, 0.14, 0.11, 0.07, 0.05, 0.02]

# ── Place of Service codes ─────────────────────────────────────────────────────
POS_CODES = ["11", "21", "22", "23", "24", "31", "81", "02"]
POS_LABELS = {
    "11": "Office",
    "21": "Inpatient Hospital",
    "22": "Outpatient Hospital",
    "23": "Emergency Room",
    "24": "ASC",
    "31": "SNF",
    "81": "Lab",
    "02": "Telehealth",
}
POS_ORDINAL = {"11": 0, "81": 1, "02": 2, "31": 3, "24": 4, "22": 5, "23": 6, "21": 7}
POS_DENIAL_ODDS = {
    "11": -0.15, "21": -0.05, "22": 0.10, "23": 0.15,
    "24": 0.20,  "31": 0.10,  "81": -0.10, "02": 0.08,
}

# ── Claim types ────────────────────────────────────────────────────────────────
CLAIM_TYPES        = ["Professional", "Institutional"]
CLAIM_TYPE_ORDINAL = {"Professional": 0, "Institutional": 1}

# ── Provider specialties: (name, denial_log_odds_adjustment) ──────────────────
SPECIALTIES = [
    ("Emergency Medicine", -0.20),
    ("Internal Medicine",   0.00),
    ("Orthopedic Surgery",  0.28),
    ("Cardiology",          0.22),
    ("Radiology",          -0.08),
    ("Neurology",           0.18),
    ("OB-GYN",              0.06),
    ("Oncology",            0.32),
    ("Psychiatry",          0.38),
    ("Urology",             0.12),
    ("Gastroenterology",    0.08),
    ("Pulmonology",         0.12),
    ("Dermatology",         0.18),
    ("Anesthesiology",     -0.12),
    ("Physical Therapy",    0.22),
]

# ── CPT category risk profiles ────────────────────────────────────────────────
# auth_required_prob: probability this CPT category needs prior auth (commercial)
# denial_log_odds: adjustment to base logit
CPT_CATEGORIES = {
    "E&M Office":           {"auth_required_prob": 0.02, "denial_odds": -0.20, "billed_range": (120, 450)},
    "E&M Hospital":         {"auth_required_prob": 0.05, "denial_odds": 0.00,  "billed_range": (250, 900)},
    "Surgery - Minor":      {"auth_required_prob": 0.45, "denial_odds": 0.22,  "billed_range": (500, 4000)},
    "Surgery - Major":      {"auth_required_prob": 0.88, "denial_odds": 0.42,  "billed_range": (3000, 60000)},
    "Imaging - Basic":      {"auth_required_prob": 0.28, "denial_odds": 0.10,  "billed_range": (200, 900)},
    "Imaging - Advanced":   {"auth_required_prob": 0.78, "denial_odds": 0.38,  "billed_range": (800, 6000)},
    "Lab / Pathology":      {"auth_required_prob": 0.04, "denial_odds": -0.12, "billed_range": (40, 600)},
    "Infusion / Injection": {"auth_required_prob": 0.65, "denial_odds": 0.32,  "billed_range": (400, 10000)},
    "Physical Therapy":     {"auth_required_prob": 0.55, "denial_odds": 0.28,  "billed_range": (80, 450)},
    "Behavioral Health":    {"auth_required_prob": 0.48, "denial_odds": 0.35,  "billed_range": (150, 700)},
    "DME":                  {"auth_required_prob": 0.72, "denial_odds": 0.38,  "billed_range": (150, 6000)},
    "Preventive":           {"auth_required_prob": 0.01, "denial_odds": -0.42, "billed_range": (80, 550)},
}

# ── ICD-10 chapter groups ──────────────────────────────────────────────────────
ICD10_CHAPTERS = [
    ("A00-B99", "Infectious",       0.00),
    ("C00-D49", "Neoplasms",        0.22),
    ("E00-E89", "Endocrine",        0.06),
    ("F01-F99", "Mental Health",    0.32),
    ("G00-G99", "Nervous System",   0.16),
    ("I00-I99", "Circulatory",      0.10),
    ("J00-J99", "Respiratory",      0.04),
    ("K00-K95", "Digestive",        0.06),
    ("M00-M99", "Musculoskeletal",  0.16),
    ("N00-N99", "Genitourinary",    0.10),
    ("O00-O99", "Obstetric",        0.04),
    ("S00-T88", "Injury/Trauma",    0.08),
    ("Z00-Z99", "Preventive/Z",    -0.22),
]

# ── Modifiers ─────────────────────────────────────────────────────────────────
MODIFIERS = ["None", "25", "59", "76", "77", "GT", "26", "TC", "KX", "52"]
MODIFIER_PROBS = [0.42, 0.12, 0.14, 0.06, 0.05, 0.05, 0.04, 0.04, 0.04, 0.04]
MODIFIER_DENIAL_ODDS = {
    "None": 0.00, "25": 0.10, "59": 0.14, "76": 0.16,
    "77":   0.13, "GT": 0.08, "26": 0.06, "TC": 0.05,
    "KX":   0.04, "52": 0.06,
}

# ── Feature lists ──────────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    # Claim financials
    "billed_amount_log",
    "num_line_items",
    "units_billed",
    "num_dx_codes",
    "num_modifiers",
    # Prior auth timing
    "days_until_auth_expiry",
    # Eligibility
    "deductible_remaining",
    "oop_remaining",
    "days_coverage_remaining",
    # Payer-provider-CPT history (from aggregated 835)
    "payer_historical_denial_rate",
    "cpt_payer_denial_rate",
    "provider_payer_denial_rate",
    "payer_first_pass_rate",
    "payer_avg_days_to_pay",
    # Timing
    "days_since_service",
    "days_to_submission",
    "month_of_service",
]

BINARY_FEATURES = [
    # Auth
    "auth_required",
    "auth_obtained",
    "auth_expired",
    "auth_dx_mismatch",
    # Eligibility
    "eligibility_verified",
    "coverage_active",
    "coordination_of_benefits",
    # Claim quality
    "duplicate_claim_flag",
    "missing_required_field",
    "invalid_modifier_combination",
    "referral_required",
    "referral_on_file",
    # Provider
    "provider_in_network",
    "provider_credentialed",
    "new_provider_payer_relationship",
    # Derived risk flags
    "timely_filing_risk",       # days_since_service > 75
    "high_auth_risk_cpt",       # CPT categories where auth_required_prob > 0.5
    "auth_gap",                 # auth_required AND NOT auth_obtained
    "coverage_gap",             # days_coverage_remaining < 0
]

ORDINAL_FEATURES = [
    "pos_code_ord",
    "claim_type_ord",
]

TARGET_ENCODE_FEATURES = [
    "specialty",
    "cpt_category",
    "icd10_chapter",
    "payer_name",
]

OHE_FEATURES = [
    "primary_modifier",
]

ALL_FEATURES = (
    NUMERIC_FEATURES
    + BINARY_FEATURES
    + ORDINAL_FEATURES
    + TARGET_ENCODE_FEATURES
    + OHE_FEATURES
)

# ── Model Hyperparameters ──────────────────────────────────────────────────────
HGBT_PARAMS = {
    "max_iter":           500,
    "max_leaf_nodes":     63,
    "learning_rate":      0.05,
    "min_samples_leaf":   40,
    "l2_regularization":  1.0,
    "class_weight":       "balanced",
    "early_stopping":     True,
    "n_iter_no_change":   50,
    "validation_fraction":0.1,
    "random_state":       RANDOM_SEED,
    "verbose":            0,
}

OPTUNA_N_TRIALS = 20
N_CV_FOLDS      = 5

# ── Scoring thresholds ────────────────────────────────────────────────────────
DENIAL_RISK_THRESHOLDS = {
    "HIGH":   0.35,   # > 3x base rate → hold and fix
    "MEDIUM": 0.18,   # ~1.5x base rate → submit with documentation
    "LOW":    0.06,   # ~0.5x base rate → normal workflow
}

# ── Evaluation thresholds ──────────────────────────────────────────────────────
MIN_AUC     = 0.75
TARGET_AUC  = 0.82
MIN_KS      = 0.40
MAX_BRIER   = 0.18
PSI_WARN    = 0.10
PSI_RETRAIN = 0.25

# ── Action map ────────────────────────────────────────────────────────────────
def get_denial_risk_tier(score: float) -> str:
    if score >= DENIAL_RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif score >= DENIAL_RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    elif score >= DENIAL_RISK_THRESHOLDS["LOW"]:
        return "LOW"
    return "CLEAR"


def get_recommended_action(row: dict) -> str:
    """Map claim attributes + top predicted reason → specific pre-submission action."""
    score      = row.get("denial_probability", 0)
    reason1    = row.get("top_denial_reason_1", "")
    duplicate  = row.get("duplicate_claim_flag", 0)
    coverage   = row.get("coverage_active", 1)
    auth_req   = row.get("auth_required", 0)
    auth_obt   = row.get("auth_obtained", 0)
    elig_verif = row.get("eligibility_verified", 0)
    timely     = row.get("timely_filing_risk", 0)
    modifier   = row.get("invalid_modifier_combination", 0)
    credentialed = row.get("provider_credentialed", 1)
    missing    = row.get("missing_required_field", 0)

    if duplicate:
        return "HOLD — Duplicate Detected, Void and Resubmit"
    if not credentialed:
        return "HOLD — Provider Credentialing Issue, Do Not Submit"
    if not coverage:
        return "HOLD — Coverage Inactive, Re-verify Eligibility (270/271)"
    if timely and score >= 0.35:
        return "URGENT — Submit Now with Timely Filing Exception Letter"
    if auth_req and not auth_obt and score >= 0.35:
        return "HOLD — Obtain Prior Authorization Before Submission"
    if not elig_verif and score >= 0.25:
        return "HOLD — Run Eligibility Check (270/271) First"
    if modifier and score >= 0.25:
        return "HOLD — Route to Coding Review (Modifier/Bundling Issue)"
    if missing and score >= 0.20:
        return "HOLD — Complete Required Claim Fields"
    if reason1 == "Medical Necessity" and score >= 0.35:
        return "REVIEW — Attach Clinical Documentation (Medical Necessity)"
    if reason1 == "Authorization" and score >= 0.20:
        return "REVIEW — Confirm Auth Number on Claim"
    if score >= 0.35:
        return "REVIEW — High Denial Risk, Attach Supporting Documentation"
    if score >= 0.18:
        return "CAUTION — Submit with Clinical Notes Attached"
    return "CLEAR — Submit as Normal"
