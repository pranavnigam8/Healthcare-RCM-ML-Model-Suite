"""
config.py — Unified RCM Scoring Pipeline
Single source of truth for paths, weights, thresholds, and output schema.
"""

import os

# ── Base paths ─────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR       = os.path.dirname(BASE_DIR)
OUTPUT_DIR     = os.path.join(BASE_DIR, "artifacts", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Model artifact paths ───────────────────────────────────────────────────────
# P2P (joblib serialized)
P2P_MODEL_PATH    = os.path.join(ROOT_DIR, "propensity_to_pay", "artifacts", "model_hgbt_v1.pkl")
P2P_ENCODER_PATH  = os.path.join(ROOT_DIR, "propensity_to_pay", "artifacts", "encoder_v1.pkl")
P2P_TRAIN_DIST    = os.path.join(ROOT_DIR, "propensity_to_pay", "artifacts", "train_score_distribution.npy")

# Denial (pickle serialized)
DENIAL_MODEL_PATH        = os.path.join(ROOT_DIR, "denial_prediction", "artifacts", "model_denial_binary_v1.pkl")
DENIAL_REASON_PATH       = os.path.join(ROOT_DIR, "denial_prediction", "artifacts", "model_denial_reason_v1.pkl")
DENIAL_ENCODER_PATH      = os.path.join(ROOT_DIR, "denial_prediction", "artifacts", "encoder_denial_binary_v1.pkl")
DENIAL_REASON_ENC_PATH   = os.path.join(ROOT_DIR, "denial_prediction", "artifacts", "encoder_denial_reason_v1.pkl")

# ── Source module paths (for sys.path injection) ───────────────────────────────
P2P_SRC_DIR    = os.path.join(ROOT_DIR, "propensity_to_pay")
DENIAL_SRC_DIR = os.path.join(ROOT_DIR, "denial_prediction")

# ── Model versions ─────────────────────────────────────────────────────────────
P2P_MODEL_VERSION    = "hgbt_v1.0"
DENIAL_MODEL_VERSION = "denial_v1.0"

# ── Combined scoring weights ───────────────────────────────────────────────────
# P2P weight higher — self-pay balance is certain dollar exposure (already billed).
# Denial weight lower — pre-submission exposure (not yet billed).
P2P_WEIGHT    = 0.60
DENIAL_WEIGHT = 0.40

# ── Combined priority tier thresholds ─────────────────────────────────────────
COMBINED_TIER_THRESHOLDS = {
    "HIGH":   0.50,   # act immediately — significant $ at risk
    "MEDIUM": 0.30,   # work this week
    "LOW":    0.15,   # monitor
}

# ── Denial aggregation config ──────────────────────────────────────────────────
HIGH_DENIAL_THRESHOLD = 0.35   # claims above this count as HIGH denial risk
MIN_DENIAL_PROB       = 0.06   # claims below this are CLEAR (exclude from at-risk calc)

# ── Celonis config (replace with real IDs in production) ──────────────────────
CELONIS_URL          = "https://your-team.celonis.cloud"
CELONIS_TOKEN        = "YOUR_API_TOKEN"            # use env var in production
CELONIS_POOL_ID      = "YOUR_DATA_POOL_ID"
CELONIS_DM_ID        = "YOUR_DATA_MODEL_ID"
UNIFIED_TABLE_NAME   = "UNIFIED_RCM_SCORES"

# ── Output column schemas ──────────────────────────────────────────────────────
# Full unified output — all columns written to local CSV
UNIFIED_OUTPUT_COLUMNS = [
    # Identity
    "account_id", "patient_id", "score_date",
    "p2p_model_version", "denial_model_version",
    # P2P scores
    "self_pay_balance",
    "propensity_score", "p2p_risk_tier",
    "p2p_expected_payment", "p2p_recommended_action",
    "p2p_top_reason_1", "p2p_top_reason_2", "p2p_top_reason_3",
    # Denial aggregates (claim-level rolled up to patient)
    "n_claims_scored",
    "max_denial_probability", "avg_denial_probability",
    "n_high_denial_claims", "denial_at_risk_dollars",
    "top_denial_reason", "top_denial_risk_tier",
    # Combined
    "combined_priority_score", "combined_priority_tier", "unified_action",
]

# Subset pushed to Celonis as Augmented Attributes (keep narrow for performance)
CELONIS_AUGMENTED_ATTRIBUTES = [
    "account_id", "patient_id", "score_date",
    "propensity_score", "p2p_risk_tier",
    "p2p_expected_payment", "p2p_recommended_action",
    "max_denial_probability", "denial_at_risk_dollars",
    "n_high_denial_claims", "top_denial_reason",
    "combined_priority_score", "combined_priority_tier", "unified_action",
]


# ── Combined action logic ──────────────────────────────────────────────────────
def get_unified_action(row) -> str:
    """
    Priority-ordered action map combining both model outputs.
    Evaluated in priority order — first match wins.
    """
    p2p_score    = row.get("propensity_score", 0)
    denial_max   = row.get("max_denial_probability", 0)
    n_claims     = row.get("n_claims_scored", 0)
    p2p_tier     = row.get("p2p_risk_tier", "")
    denial_tier  = row.get("top_denial_risk_tier", "CLEAR")
    balance      = row.get("self_pay_balance", 0)

    # Both signals fire at the same time — highest urgency
    if p2p_score >= 0.40 and denial_max >= HIGH_DENIAL_THRESHOLD:
        return "URGENT — Resolve Denial Risk AND Collect Balance"

    # Denial at risk, patient likely to pay — fix claims first
    if denial_max >= HIGH_DENIAL_THRESHOLD and p2p_score >= 0.20:
        return "HOLD CLAIMS — Fix Denial Risk Before Collecting"

    # High propensity, no claim risk — focus on collections
    if p2p_score >= 0.40 and balance > 3000:
        return "COLLECT — Priority Outreach (High Value)"

    if p2p_score >= 0.40:
        return "COLLECT — Direct Outreach"

    # Denial risk even if low propensity — still worth fixing claims
    if denial_max >= HIGH_DENIAL_THRESHOLD and n_claims > 0:
        return "HOLD CLAIMS — High Denial Risk (Review Claims)"

    if p2p_score >= 0.20:
        return "COLLECT — Automated Outreach / Digital Nudge"

    if denial_max >= 0.18 and n_claims > 0:
        return "REVIEW CLAIMS — Moderate Denial Risk"

    return "MONITOR — Low Priority"


# ── Combined tier ──────────────────────────────────────────────────────────────
def get_combined_tier(score: float) -> str:
    if score >= COMBINED_TIER_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif score >= COMBINED_TIER_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    elif score >= COMBINED_TIER_THRESHOLDS["LOW"]:
        return "LOW"
    return "MONITOR"
