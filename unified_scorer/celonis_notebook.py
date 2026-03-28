"""
celonis_notebook.py — Celonis ML Workbench integration for the Unified RCM Scoring Pipeline.

PURPOSE:
    Run this notebook inside Celonis ML Workbench (or as a PyCelonis script) to:
      1. Pull account + claim data from your Celonis Data Model via PQL
      2. Score all records through both ML models (P2P + Denial)
      3. Push scores back to Celonis as Augmented Attributes

PREREQUISITES (install in ML Workbench kernel):
    pip install pycelonis scikit-learn joblib numpy pandas scipy

USAGE:
    - Set CELONIS_URL and CELONIS_TOKEN (or use environment variables)
    - Set POOL_ID and DM_ID to match your Celonis Data Pool and Data Model
    - Run all cells top to bottom

ARCHITECTURE:
    Celonis DM (PQL pull)
        ↓
    Python scoring (P2P model + Denial model)
        ↓
    Celonis Augmented Attributes (score writeback)

AUGMENTED ATTRIBUTES PUSHED (14 columns):
    account_id, patient_id, score_date,
    propensity_score, p2p_risk_tier,
    p2p_expected_payment, p2p_recommended_action,
    max_denial_probability, denial_at_risk_dollars,
    n_high_denial_claims, top_denial_reason,
    combined_priority_score, combined_priority_tier, unified_action
"""

# ═══════════════════════════════════════════════════════════════
# CELL 1 — Configuration
# ═══════════════════════════════════════════════════════════════

import os
import sys
import json
import pickle
import joblib
import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("celonis_rcm")

# ── Celonis connection (override with env vars in production) ──────────────────
CELONIS_URL   = os.getenv("CELONIS_URL",   "https://your-team.celonis.cloud")
CELONIS_TOKEN = os.getenv("CELONIS_TOKEN", "YOUR_API_TOKEN")     # ← replace
POOL_ID       = os.getenv("CELONIS_POOL_ID", "YOUR_POOL_ID")     # ← replace
DM_ID         = os.getenv("CELONIS_DM_ID",  "YOUR_DM_ID")       # ← replace

# ── Celonis table names (must match your Data Model) ──────────────────────────
#   These are the exact table names as loaded into the DM.
ACCOUNTS_TABLE  = "ACCOUNTS"         # account-level table (P2P features)
CLAIMS_TABLE    = "CLAIMS"           # claim-level table   (Denial features)
SCORES_TABLE    = "UNIFIED_RCM_SCORES"  # optional: separate scores table

# ── Model artifact paths (adjust if running remotely — upload to Workbench first)
BASE_DIR = Path(__file__).parent if "__file__" in dir() else Path.cwd()
ROOT_DIR = BASE_DIR.parent

P2P_MODEL_PATH        = ROOT_DIR / "propensity_to_pay"  / "artifacts" / "model_hgbt_v1.pkl"
P2P_ENCODER_PATH      = ROOT_DIR / "propensity_to_pay"  / "artifacts" / "encoder_v1.pkl"
P2P_TRAIN_DIST        = ROOT_DIR / "propensity_to_pay"  / "artifacts" / "train_score_distribution.npy"
DENIAL_MODEL_PATH     = ROOT_DIR / "denial_prediction"  / "artifacts" / "model_denial_binary_v1.pkl"
DENIAL_REASON_PATH    = ROOT_DIR / "denial_prediction"  / "artifacts" / "model_denial_reason_v1.pkl"
DENIAL_ENCODER_PATH   = ROOT_DIR / "denial_prediction"  / "artifacts" / "encoder_denial_binary_v1.pkl"
DENIAL_REASON_ENC_PATH = ROOT_DIR / "denial_prediction" / "artifacts" / "encoder_denial_reason_v1.pkl"

# Add source dirs to path so scorer modules can import their configs
sys.path.insert(0, str(ROOT_DIR / "propensity_to_pay"))
sys.path.insert(0, str(ROOT_DIR / "denial_prediction"))
sys.path.insert(0, str(BASE_DIR))

log.info("Configuration loaded.")


# ═══════════════════════════════════════════════════════════════
# CELL 2 — Connect to Celonis
# ═══════════════════════════════════════════════════════════════

def connect_celonis():
    """
    Returns a (celonis, data_model) tuple.
    PyCelonis ≥ 2.x uses pycelonis.get_celonis().
    PyCelonis 1.x uses Celonis(url, token, key_type).
    """
    try:
        from pycelonis import get_celonis
        c = get_celonis(url=CELONIS_URL, api_token=CELONIS_TOKEN)
    except ImportError:
        from pycelonis import Celonis
        c = Celonis(url=CELONIS_URL, api_token=CELONIS_TOKEN, key_type="USER_KEY")

    pool = c.get_data_integration().get_data_pool(POOL_ID)
    dm   = pool.get_data_model(DM_ID)
    log.info("Connected to Celonis: %s", CELONIS_URL)
    return c, dm


# ── Uncomment to test connection:
# celonis, dm = connect_celonis()
# log.info("Data model tables: %s", [t.name for t in dm.get_tables()])


# ═══════════════════════════════════════════════════════════════
# CELL 3 — PQL Queries to Pull Data
# ═══════════════════════════════════════════════════════════════

#
# ACCOUNTS PQL — pulls all columns needed by the P2P feature pipeline.
# Column names must match exactly what PropensityFeaturePipeline expects.
# Adjust table/column names to match your actual Data Model.
#
ACCOUNTS_PQL = f"""
SELECT
    "{ACCOUNTS_TABLE}"."account_id",
    "{ACCOUNTS_TABLE}"."patient_id",
    "{ACCOUNTS_TABLE}"."self_pay_balance",
    "{ACCOUNTS_TABLE}"."age",
    "{ACCOUNTS_TABLE}"."insurance_type",
    "{ACCOUNTS_TABLE}"."prior_balance",
    "{ACCOUNTS_TABLE}"."prior_payment_rate",
    "{ACCOUNTS_TABLE}"."days_outstanding",
    "{ACCOUNTS_TABLE}"."prior_payment_count",
    "{ACCOUNTS_TABLE}"."prior_denial_count",
    "{ACCOUNTS_TABLE}"."num_prior_accounts",
    "{ACCOUNTS_TABLE}"."on_payment_plan",
    "{ACCOUNTS_TABLE}"."nsa_dispute_flag",
    "{ACCOUNTS_TABLE}"."new_patient_flag",
    "{ACCOUNTS_TABLE}"."svi_score",
    "{ACCOUNTS_TABLE}"."contact_attempts",
    "{ACCOUNTS_TABLE}"."last_contact_days_ago",
    "{ACCOUNTS_TABLE}"."payer_id",
    "{ACCOUNTS_TABLE}"."facility_type",
    "{ACCOUNTS_TABLE}"."service_line",
    "{ACCOUNTS_TABLE}"."drg_weight"
"""

#
# CLAIMS PQL — pulls all columns needed by the Denial feature pipeline.
# Only pull open / active claims (not yet denied or paid).
#
CLAIMS_PQL = f"""
SELECT
    "{CLAIMS_TABLE}"."claim_id",
    "{CLAIMS_TABLE}"."patient_id",
    "{CLAIMS_TABLE}"."payer_id",
    "{CLAIMS_TABLE}"."payer_name",
    "{CLAIMS_TABLE}"."cpt_category",
    "{CLAIMS_TABLE}"."primary_cpt",
    "{CLAIMS_TABLE}"."billed_amount",
    "{CLAIMS_TABLE}"."days_since_service",
    "{CLAIMS_TABLE}"."prior_auth_obtained",
    "{CLAIMS_TABLE}"."referring_provider_id",
    "{CLAIMS_TABLE}"."facility_type",
    "{CLAIMS_TABLE}"."icd10_primary",
    "{CLAIMS_TABLE}"."submission_attempt",
    "{CLAIMS_TABLE}"."is_duplicate_flag",
    "{CLAIMS_TABLE}"."coordination_of_benefits",
    "{CLAIMS_TABLE}"."modifiers_used",
    "{CLAIMS_TABLE}"."units_billed",
    "{CLAIMS_TABLE}"."place_of_service",
    "{CLAIMS_TABLE}"."rendering_provider_specialty"
"""


def pull_data_from_celonis(dm) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pull accounts and claims from Celonis via PQL."""
    from pycelonis.pql import PQL, PQLColumn

    log.info("Pulling accounts from Celonis DM...")
    accounts_query = PQL()
    for col in ACCOUNTS_PQL.strip().split("\n"):
        col = col.strip().rstrip(",")
        if col.startswith('"'):
            accounts_query += PQLColumn(name=col.split(".")[-1].strip('"'), query=col)
    accounts_df = dm.get_data_frame(accounts_query)
    log.info("  Pulled %d accounts.", len(accounts_df))

    log.info("Pulling claims from Celonis DM...")
    claims_query = PQL()
    for col in CLAIMS_PQL.strip().split("\n"):
        col = col.strip().rstrip(",")
        if col.startswith('"'):
            claims_query += PQLColumn(name=col.split(".")[-1].strip('"'), query=col)
    claims_df = dm.get_data_frame(claims_query)
    log.info("  Pulled %d claims.", len(claims_df))

    return accounts_df, claims_df


# ═══════════════════════════════════════════════════════════════
# CELL 4 — Load ML Artifacts
# ═══════════════════════════════════════════════════════════════

def load_artifacts():
    """Load all 6 model artifacts. Returns a dict."""
    artifacts = {}

    log.info("Loading P2P model (joblib)...")
    artifacts["p2p_model"]    = joblib.load(P2P_MODEL_PATH)
    artifacts["p2p_pipeline"] = joblib.load(P2P_ENCODER_PATH)
    artifacts["p2p_train_dist"] = np.load(P2P_TRAIN_DIST)
    log.info("  ✓ P2P model + pipeline loaded.")

    log.info("Loading Denial models (pickle)...")
    with open(DENIAL_MODEL_PATH,    "rb") as f: artifacts["denial_model"]           = pickle.load(f)
    with open(DENIAL_REASON_PATH,   "rb") as f: artifacts["denial_reason"]          = pickle.load(f)
    with open(DENIAL_ENCODER_PATH,  "rb") as f: artifacts["denial_pipeline"]        = pickle.load(f)
    with open(DENIAL_REASON_ENC_PATH,"rb") as f: artifacts["denial_reason_pipeline"] = pickle.load(f)
    log.info("  ✓ Denial binary + reason models loaded.")

    return artifacts


# ═══════════════════════════════════════════════════════════════
# CELL 5 — Score Accounts (P2P)
# ═══════════════════════════════════════════════════════════════

def score_accounts_p2p(accounts_df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Score all accounts through the Propensity to Pay model."""
    from config import get_risk_tier, get_recommended_action   # P2P config

    log.info("Scoring %d accounts (P2P)...", len(accounts_df))

    pipeline = artifacts["p2p_pipeline"]
    model    = artifacts["p2p_model"]

    X = pipeline.transform(accounts_df)
    proba = model.predict_proba(X)[:, 1]

    out = accounts_df.copy()
    out["propensity_score"]        = proba.round(4)
    out["p2p_risk_tier"]           = [get_risk_tier(p) for p in proba]
    out["p2p_recommended_action"]  = [get_recommended_action(p, row) for p, (_, row)
                                       in zip(proba, accounts_df.iterrows())]
    out["p2p_expected_payment"]    = (proba * out.get("self_pay_balance", 0)).round(2)
    out["p2p_model_version"]       = "hgbt_v1.0"

    tier_counts = out["p2p_risk_tier"].value_counts()
    log.info("  P2P tiers — HIGH: %d  MEDIUM: %d  LOW: %d  WATCH: %d",
             tier_counts.get("HIGH", 0), tier_counts.get("MEDIUM", 0),
             tier_counts.get("LOW", 0),  tier_counts.get("WATCH", 0))
    return out


# ═══════════════════════════════════════════════════════════════
# CELL 6 — Score Claims (Denial)
# ═══════════════════════════════════════════════════════════════

def score_claims_denial(claims_df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Score all claims through the Denial binary + reason models."""
    from config import get_denial_risk_tier, DENIAL_RISK_THRESHOLDS   # Denial config

    if claims_df.empty:
        log.info("No claims to score.")
        return claims_df.copy()

    log.info("Scoring %d claims (Denial)...", len(claims_df))

    pipeline = artifacts["denial_pipeline"]
    model    = artifacts["denial_model"]

    X_bin        = pipeline.transform(claims_df)
    denial_probs = model.predict_proba(X_bin)[:, 1]

    # Run reason model only on medium+ risk claims (saves compute)
    medium_plus = denial_probs >= DENIAL_RISK_THRESHOLDS["LOW"]
    n_reason    = medium_plus.sum()
    log.info("  Running reason model on %d medium+ risk claims...", n_reason)

    top_reasons_1 = np.full(len(claims_df), "—", dtype=object)
    top_reasons_2 = np.full(len(claims_df), "—", dtype=object)
    top_reasons_3 = np.full(len(claims_df), "—", dtype=object)
    top_probs_1   = np.zeros(len(claims_df))
    top_probs_2   = np.zeros(len(claims_df))
    top_probs_3   = np.zeros(len(claims_df))

    if n_reason > 0:
        df_medium = claims_df[medium_plus].copy().reset_index(drop=True)
        df_medium["denied"] = 1
        X_reason     = artifacts["denial_reason_pipeline"].transform(df_medium)
        reason_preds = artifacts["denial_reason"].predict_reasons(X_reason, top_k=3)
        idx_medium   = np.where(medium_plus)[0]
        for arr_i, claim_i in enumerate(idx_medium):
            top_reasons_1[claim_i] = reason_preds[arr_i][0][0]
            top_probs_1[claim_i]   = reason_preds[arr_i][0][1]
            if len(reason_preds[arr_i]) > 1:
                top_reasons_2[claim_i] = reason_preds[arr_i][1][0]
                top_probs_2[claim_i]   = reason_preds[arr_i][1][1]
            if len(reason_preds[arr_i]) > 2:
                top_reasons_3[claim_i] = reason_preds[arr_i][2][0]
                top_probs_3[claim_i]   = reason_preds[arr_i][2][1]

    out = claims_df.copy()
    out["denial_probability"]   = denial_probs.round(4)
    out["denial_risk_tier"]     = [get_denial_risk_tier(p) for p in denial_probs]
    out["denial_model_version"] = "denial_v1.0"
    out["top_denial_reason_1"]  = top_reasons_1
    out["top_denial_prob_1"]    = top_probs_1.round(3)
    out["top_denial_reason_2"]  = top_reasons_2
    out["top_denial_prob_2"]    = top_probs_2.round(3)
    out["top_denial_reason_3"]  = top_reasons_3
    out["top_denial_prob_3"]    = top_probs_3.round(3)

    tier_counts = out["denial_risk_tier"].value_counts()
    log.info("  Denial tiers — HIGH: %d  MEDIUM: %d  LOW: %d  CLEAR: %d",
             tier_counts.get("HIGH", 0), tier_counts.get("MEDIUM", 0),
             tier_counts.get("LOW",  0), tier_counts.get("CLEAR", 0))
    return out


# ═══════════════════════════════════════════════════════════════
# CELL 7 — Aggregate + Join + Combined Score
# ═══════════════════════════════════════════════════════════════

def build_unified_scores(scored_accounts: pd.DataFrame,
                         scored_claims: pd.DataFrame,
                         score_date: str) -> pd.DataFrame:
    """
    Aggregate claim-level denial scores → join to accounts → compute combined score.
    Reuses the same aggregator + combined_scorer from the local pipeline.
    """
    from aggregator     import aggregate_claims
    from combined_scorer import compute_combined

    log.info("Aggregating claim scores to patient level...")
    denial_agg = aggregate_claims(scored_claims)

    log.info("LEFT JOINing denial aggregates to accounts...")
    if denial_agg.empty:
        merged = scored_accounts.copy()
    else:
        merged = pd.merge(scored_accounts, denial_agg, on="patient_id", how="left")

    log.info("Computing combined priority scores...")
    unified_df = compute_combined(merged, score_date)

    log.info("  Unified: %d accounts scored.", len(unified_df))
    return unified_df


# ═══════════════════════════════════════════════════════════════
# CELL 8 — Push Scores Back to Celonis
# ═══════════════════════════════════════════════════════════════

#
# HOW CELONIS AUGMENTED ATTRIBUTES WORK:
# ─────────────────────────────────────────────────────────────────────
# Augmented Attributes (AAs) are writable columns attached to a DM table
# without requiring a Data Job or DM reload.
#
# The write pattern with PyCelonis:
#   1. Get (or create) an AA on the target table
#   2. Call aa.save_values(dataframe) — the df must have the PK column
#      (e.g., account_id) and the value column
#   3. Values are visible in Studio dashboards immediately
#
# Each ML score column = one Augmented Attribute.
# We push 14 columns → 14 AAs on the ACCOUNTS table.
#
# If the AA doesn't exist yet, use the Admin UI:
#   Knowledge Model → Augmented Attributes → Add new
#   Or use PyCelonis aa creation API (shown in create_augmented_attributes()).
#

CELONIS_AA_COLUMNS = [
    # (column_in_unified_df,         aa_name_in_celonis,          column_type)
    ("score_date",                   "ML_SCORE_DATE",              "STRING"),
    ("propensity_score",             "ML_P2P_PROPENSITY_SCORE",    "FLOAT"),
    ("p2p_risk_tier",                "ML_P2P_RISK_TIER",           "STRING"),
    ("p2p_expected_payment",         "ML_P2P_EXPECTED_PAYMENT",    "FLOAT"),
    ("p2p_recommended_action",       "ML_P2P_ACTION",              "STRING"),
    ("max_denial_probability",       "ML_DENIAL_MAX_PROB",         "FLOAT"),
    ("denial_at_risk_dollars",       "ML_DENIAL_AT_RISK_DOLLARS",  "FLOAT"),
    ("n_high_denial_claims",         "ML_DENIAL_HIGH_CLAIM_COUNT", "INTEGER"),
    ("top_denial_reason",            "ML_DENIAL_TOP_REASON",       "STRING"),
    ("combined_priority_score",      "ML_COMBINED_PRIORITY_SCORE", "FLOAT"),
    ("combined_priority_tier",       "ML_COMBINED_PRIORITY_TIER",  "STRING"),
    ("unified_action",               "ML_UNIFIED_ACTION",          "STRING"),
]

ACCOUNT_PK = "account_id"   # Must be the primary key column of your ACCOUNTS table


def get_or_create_aa(dm, table_name: str, aa_name: str, col_type: str):
    """
    Get an existing Augmented Attribute or create it if it doesn't exist.
    col_type: 'STRING' | 'FLOAT' | 'INTEGER'
    """
    try:
        aa = dm.get_augmented_attribute(table_name, aa_name)
        log.debug("  AA exists: %s", aa_name)
        return aa
    except Exception:
        log.info("  Creating AA: %s (%s) on %s", aa_name, col_type, table_name)
        aa = dm.create_augmented_attribute(
            table_name=table_name,
            attribute_name=aa_name,
            attribute_type=col_type,
        )
        return aa


def push_scores_to_celonis(dm, unified_df: pd.DataFrame) -> None:
    """
    Push all ML score columns as Augmented Attributes on the ACCOUNTS table.

    Each column is pushed individually. PyCelonis handles batching internally.
    account_id must be the PK column of your Accounts DM table.
    """
    log.info("Pushing %d scored accounts to Celonis (%d AA columns)...",
             len(unified_df), len(CELONIS_AA_COLUMNS))

    if ACCOUNT_PK not in unified_df.columns:
        raise ValueError(f"account_id column '{ACCOUNT_PK}' not found in scored DataFrame")

    for df_col, aa_name, col_type in CELONIS_AA_COLUMNS:
        if df_col not in unified_df.columns:
            log.warning("  Skipping AA %s — column '%s' not in DataFrame", aa_name, df_col)
            continue

        aa  = get_or_create_aa(dm, ACCOUNTS_TABLE, aa_name, col_type)
        push_df = unified_df[[ACCOUNT_PK, df_col]].rename(columns={df_col: aa_name})

        # Coerce types
        if col_type == "FLOAT":
            push_df[aa_name] = push_df[aa_name].astype(float)
        elif col_type == "INTEGER":
            push_df[aa_name] = push_df[aa_name].fillna(0).astype(int)
        else:
            push_df[aa_name] = push_df[aa_name].fillna("").astype(str)

        aa.save_values(push_df)
        log.info("  ✓ Pushed AA: %s (%d values)", aa_name, len(push_df))

    log.info("All Augmented Attributes updated.")


# ═══════════════════════════════════════════════════════════════
# CELL 9 — Optional: Write to Celonis Data Pool (SQL table push)
# ═══════════════════════════════════════════════════════════════
#
# Alternative approach: instead of Augmented Attributes, push the full
# unified scored CSV as a new table in the Data Pool, then join it to
# the ACCOUNTS table in the Data Model.
#
# This is better when:
#   - You want to keep the full 30+ column score table in Celonis
#   - You need to query score history (AA only stores current value)
#   - You want to use the scores in SQL Transformations
#

def push_to_data_pool(pool, unified_df: pd.DataFrame, score_date: str) -> None:
    """
    Push unified scores as a staging table in the Celonis Data Pool.
    The table will be named UNIFIED_RCM_SCORES_YYYYMMDD.
    """
    from pycelonis.pql import PQLColumn

    table_name = f"UNIFIED_RCM_SCORES_{score_date.replace('-', '')}"
    log.info("Pushing %d rows to Data Pool table: %s", len(unified_df), table_name)

    # Select only Celonis push columns (keep it lean)
    push_cols = [
        "account_id", "patient_id", "score_date",
        "propensity_score", "p2p_risk_tier", "p2p_expected_payment",
        "p2p_recommended_action", "max_denial_probability",
        "denial_at_risk_dollars", "n_high_denial_claims", "top_denial_reason",
        "combined_priority_score", "combined_priority_tier", "unified_action",
        "p2p_model_version", "denial_model_version",
    ]
    push_df = unified_df[[c for c in push_cols if c in unified_df.columns]].copy()

    pool.create_table(push_df, table_name=table_name, if_exists="replace")
    log.info("  ✓ Table created in Data Pool: %s", table_name)
    log.info("  Next: add this table to your Data Model and join on account_id")


# ═══════════════════════════════════════════════════════════════
# CELL 10 — Full Orchestration (run this cell to score + push)
# ═══════════════════════════════════════════════════════════════

def run_celonis_scoring_pipeline(
    push_augmented_attributes: bool = True,
    push_data_pool_table: bool = False,
    save_local_csv: bool = True,
    output_dir: str = str(BASE_DIR / "artifacts" / "output"),
) -> pd.DataFrame:
    """
    Full end-to-end Celonis ML scoring run:
      1. Connect to Celonis
      2. Pull accounts + claims via PQL
      3. Load ML artifacts
      4. Score both models
      5. Compute combined priority
      6. Push back as Augmented Attributes (and/or Data Pool table)

    Args:
        push_augmented_attributes : Write scores to Celonis AAs (recommended for dashboards)
        push_data_pool_table      : Also write full score CSV to Data Pool
        save_local_csv            : Save local backup of scored output
        output_dir                : Local backup directory

    Returns:
        unified_df : The full scored DataFrame
    """
    score_date = datetime.now().strftime("%Y-%m-%d")
    date_tag   = score_date.replace("-", "")

    print(f"\n{'='*65}")
    print(f"  Celonis RCM Scoring Pipeline  |  {score_date}")
    print(f"{'='*65}")

    # ── 1. Connect ────────────────────────────────────────────────────────────
    print("\n[1/6] Connecting to Celonis...")
    celonis, dm = connect_celonis()
    pool = celonis.get_data_integration().get_data_pool(POOL_ID)

    # ── 2. Pull data ──────────────────────────────────────────────────────────
    print("\n[2/6] Pulling data from Celonis via PQL...")
    accounts_df, claims_df = pull_data_from_celonis(dm)

    # ── 3. Load artifacts ─────────────────────────────────────────────────────
    print("\n[3/6] Loading model artifacts...")
    artifacts = load_artifacts()

    # ── 4. Score ──────────────────────────────────────────────────────────────
    print("\n[4/6] Scoring accounts (P2P) + claims (Denial)...")
    scored_accounts = score_accounts_p2p(accounts_df, artifacts)
    scored_claims   = score_claims_denial(claims_df,  artifacts)

    # ── 5. Combine ────────────────────────────────────────────────────────────
    print("\n[5/6] Building unified scores...")
    unified_df = build_unified_scores(scored_accounts, scored_claims, score_date)

    # ── 6. Push back to Celonis ───────────────────────────────────────────────
    print("\n[6/6] Writing scores back to Celonis...")

    if push_augmented_attributes:
        push_scores_to_celonis(dm, unified_df)

    if push_data_pool_table:
        push_to_data_pool(pool, unified_df, score_date)

    # ── Local backup ──────────────────────────────────────────────────────────
    if save_local_csv:
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, f"celonis_scored_{date_tag}.csv")
        unified_df.to_csv(csv_path, index=False)
        log.info("Local backup saved → %s", csv_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    tier_counts = unified_df["combined_priority_tier"].value_counts()
    exp_collections = unified_df["p2p_expected_payment"].sum()
    denial_at_risk  = unified_df.get("denial_at_risk_dollars", pd.Series([0])).sum()

    print(f"\n{'='*65}")
    print(f"  ✅ Celonis scoring pipeline complete")
    print(f"     Accounts scored : {len(unified_df):,}")
    print(f"     HIGH priority   : {tier_counts.get('HIGH', 0):,}")
    print(f"     MEDIUM priority : {tier_counts.get('MEDIUM', 0):,}")
    print(f"     Expected collections : ${exp_collections:,.0f}")
    print(f"     Denial $ at risk     : ${denial_at_risk:,.0f}")
    print(f"{'='*65}\n")

    return unified_df


# ═══════════════════════════════════════════════════════════════
# CELL 11 — Celonis Studio Setup Guide (printed as reference)
# ═══════════════════════════════════════════════════════════════

CELONIS_SETUP_GUIDE = """
╔══════════════════════════════════════════════════════════════════╗
║   CELONIS STUDIO SETUP — After Pushing Augmented Attributes     ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  STEP 1: Knowledge Model                                         ║
║  ─────────────────────────────────────────────────────────────   ║
║  Add each ML_* column as a Calculated Attribute in the KM,      ║
║  pointing to the Augmented Attribute:                            ║
║                                                                  ║
║    id: ML_P2P_PROPENSITY_SCORE                                   ║
║    displayName: P2P Propensity Score                             ║
║    pql: "ACCOUNTS"."ML_P2P_PROPENSITY_SCORE"                    ║
║    columnType: float                                             ║
║    format: ".1%"                                                 ║
║                                                                  ║
║  STEP 2: Worklist — RCM Priority Queue                           ║
║  ─────────────────────────────────────────────────────────────   ║
║  Table component columns:                                        ║
║    account_id | patient_id | combined_priority_tier             ║
║    combined_priority_score | propensity_score                   ║
║    p2p_expected_payment | max_denial_probability                 ║
║    denial_at_risk_dollars | unified_action                       ║
║                                                                  ║
║  Sort: combined_priority_score DESC                              ║
║  Filters: combined_priority_tier IN ('HIGH', 'MEDIUM')           ║
║                                                                  ║
║  STEP 3: KPIs to add to Executive Dashboard                      ║
║  ─────────────────────────────────────────────────────────────   ║
║  Total Expected Collections:                                     ║
║    SUM("ACCOUNTS"."ML_P2P_EXPECTED_PAYMENT")                    ║
║                                                                  ║
║  Total Denial $ at Risk:                                         ║
║    SUM("ACCOUNTS"."ML_DENIAL_AT_RISK_DOLLARS")                  ║
║                                                                  ║
║  High Priority Account Count:                                    ║
║    COUNT(FILTER("ACCOUNTS"."ML_COMBINED_PRIORITY_TIER"          ║
║                 = 'HIGH'))                                       ║
║                                                                  ║
║  Mean Propensity Score:                                          ║
║    AVG("ACCOUNTS"."ML_P2P_PROPENSITY_SCORE")                    ║
║                                                                  ║
║  STEP 4: Action Flow — Daily Scheduling                          ║
║  ─────────────────────────────────────────────────────────────   ║
║  Schedule the ML Workbench notebook to run daily at 6AM:        ║
║    Action Flow → Scheduled → CRON: 0 6 * * *                   ║
║    Module: ML Workbench → Run Notebook                           ║
║    Notebook: This notebook (celonis_notebook.py)                 ║
║    On completion: trigger "Reload Data Model" module            ║
║                                                                  ║
║  STEP 5: Trigger → Alert on High Priority New Accounts          ║
║  ─────────────────────────────────────────────────────────────   ║
║    Trigger PQL:                                                  ║
║      FILTER "ACCOUNTS"."ML_COMBINED_PRIORITY_TIER" = 'HIGH'     ║
║        AND "ACCOUNTS"."ML_SCORE_DATE" = today()                 ║
║    → Action Flow: send email / create task in ServiceNow         ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(CELONIS_SETUP_GUIDE)

    # ── To run scoring against real Celonis (set IDs above first):
    # unified_df = run_celonis_scoring_pipeline(
    #     push_augmented_attributes=True,
    #     push_data_pool_table=False,
    #     save_local_csv=True,
    # )

    # ── To test the scoring logic locally without Celonis connection:
    print("Running LOCAL test (no Celonis connection)...")
    print("Loading artifacts + synthetic data...\n")

    # Inject the same path setup used by run.py
    sys.path.insert(0, str(ROOT_DIR / "propensity_to_pay"))
    sys.path.insert(0, str(ROOT_DIR / "denial_prediction"))

    from pipeline import run_unified_pipeline
    from propensity_to_pay.data_generator import generate_all
    from denial_prediction.data_generator import generate_claims

    accounts_raw = generate_all(n=500, seed=2026)
    accounts_df  = accounts_raw.drop(columns=["paid_within_90_days"], errors="ignore")

    claims_raw   = generate_claims(n=1500, seed=2027)
    claims_df    = claims_raw.drop(columns=["denied", "denial_reason"], errors="ignore")

    import numpy as np
    rng = np.random.default_rng(42)
    account_pids = accounts_df["patient_id"].values
    linked_pids  = rng.choice(account_pids, size=int(1500 * 0.70), replace=True)
    unlinked     = [f"PAT-{rng.integers(900000, 999999):08d}" for _ in range(1500 - len(linked_pids))]
    all_pids     = list(linked_pids) + unlinked
    rng.shuffle(all_pids)
    claims_df    = claims_df.copy()
    claims_df["patient_id"] = all_pids

    unified_df = run_unified_pipeline(accounts_df, claims_df)

    print("\nTop 5 HIGH priority accounts:")
    display_cols = ["account_id", "combined_priority_tier", "combined_priority_score",
                    "propensity_score", "max_denial_probability", "unified_action"]
    display_cols = [c for c in display_cols if c in unified_df.columns]
    high = unified_df[unified_df["combined_priority_tier"] == "HIGH"]
    print(high[display_cols].head(5).to_string(index=False))

    print("\n" + CELONIS_SETUP_GUIDE)
