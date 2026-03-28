"""
Propensity to Pay v2
Trained on real Celonis column names from:
  - Inventory / AR Master table
  - Transactional / Cash table

MLWB-ready: feature pipeline accepts exact Celonis column names.
"""

import os

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(BASE_DIR, "data")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
REPORT_DIR   = os.path.join(BASE_DIR, "reports")

# ── Celonis Column Name Mappings (exact → snake_case) ───────────────────────
# Inventory / AR Master
AR_MASTER_RENAME = {
    "Account Key":              "account_key",
    "Debtor Number":            "debtor_number",
    "Client Code":              "client_code",
    "Project Type Code":        "project_type_code",
    "Parent Company":           "parent_company",
    "Client Name":              "client_name",
    "Packet Number":            "packet_number",
    "Financial Class":          "financial_class",
    "Insurance Name":           "insurance_name",
    "Insurance Level 1":        "insurance_level_1",
    "Assign Date":              "assign_date",
    "Last Action Date":         "last_action_date",
    "Last Col Activity Date":   "last_col_activity_date",
    "Last Status Change Date":  "last_status_change_date",
    "RSStatusChgDate":          "rs_status_chg_date",
    "Admit Date":               "admit_date",
    "Discharge Date":           "discharge_date",
    "Current Balance":          "current_balance",
    "Adj Placement Amount":     "adj_placement_amount",
    "Status Code":              "status_code",
    "Description":              "description",
    "First Work Date":          "first_work_date",
    "Last Work Date":           "last_work_date",
    "Next Work Date":           "next_work_date",
    "Last Payment Date":        "last_payment_date",
    "Last Auto Work":           "last_auto_work",
    "Last Manl Work":           "last_manl_work",
    "Manl Work Count":          "manl_work_count",
    "Detail Seq Num By Month":  "detail_seq_num_by_month",
    "General Enquire Request":  "general_enquire_request",
    "General Enquire Response": "general_enquire_response",
    "High Priority Request":    "high_priority_request",
    "High Priority Response":   "high_priority_response",
    "Adj Request":              "adj_request",
    "Adj Rev Complete":         "adj_rev_complete",
    "Financial Class":          "financial_class",
    "Status Level 1":           "status_level_1",
    "Status Level 2":           "status_level_2",
    "Status Level 3":           "status_level_3",
    "Desk Number":              "desk_number",
    "All Ins Bal":              "all_ins_bal",
    "Ismydn":                   "ismydn",
    "Ismypy":                   "ismypy",
    "Ismynr":                   "ismynr",
    "Total Commission":         "total_commission",
    "Total Collected":          "total_collected",
    "Total Charges":            "total_charges",
    "PRIMARY INV":              "primary_inv",
    "SECONDARY INV":            "secondary_inv",
}

# Transactional / Cash
TRANS_RENAME = {
    "DebtorNumber":    "debtor_number",
    "TransDate":       "trans_date",
    "TransPostedDate": "trans_posted_date",
    "RptPeriod":       "rpt_period",
    "CommissionAmt":   "commission_amt",
    "TransAmt":        "trans_amt",
    "TransType":       "trans_type",
    "SourceSystem":    "source_system",
    "ClientCode":      "client_code",
    "OperatingCenter": "operating_center",
    "Pri Inv":         "pri_inv",
    "Sec Inv":         "sec_inv",
    "ParentCompany":   "parent_company",
    "DeskNo":          "desk_no",
    "PostedBy":        "posted_by",
    "ReceivedFrom":    "received_from",
    "TransID":         "trans_id",
    "TransCode":       "trans_code",
    "Source":          "source",
    "AccountKey":      "account_key",
}

# ── Model Features ───────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "current_balance",
    "adj_placement_amount",
    "total_collected",
    "total_charges",
    "total_commission",
    "all_ins_bal",
    "manl_work_count",
    "days_since_assign",
    "days_since_last_action",
    "days_since_last_col_activity",
    "days_since_last_payment",
    "collection_rate",
    "balance_to_placement_ratio",
    "ins_coverage_ratio",
    # aggregated from Transactional
    "n_payments",
    "total_paid_amount",
    "avg_payment_amt",
    "days_since_last_trans",
    "payment_frequency",
]

CATEGORICAL_FEATURES = [
    "financial_class",
    "insurance_name",
    "insurance_level_1",
    "status_code",
    "project_type_code",
    "operating_center",
    "status_level_1",
]

BINARY_FEATURES = [
    "ismydn",
    "ismypy",
    "ismynr",
    "has_secondary_insurance",
    "has_general_enquiry",
    "has_high_priority",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET      = "paid_flag"
ACCOUNT_ID  = "account_key"

# ── Training Config ──────────────────────────────────────────────────────────
HGBT_PARAMS = {
    "max_iter": 500,
    "max_depth": 6,
    "min_samples_leaf": 30,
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

# ── Risk Tiers & Actions ─────────────────────────────────────────────────────
TIER_HIGH   = 0.65
TIER_MEDIUM = 0.35


def get_risk_tier(score: float) -> str:
    if score >= TIER_HIGH:   return "HIGH"
    if score >= TIER_MEDIUM: return "MEDIUM"
    return "LOW"


def get_recommended_action(tier: str, balance: float, ismypy: int = 0) -> str:
    if ismypy:
        return "MONITOR_PAYMENT_PLAN"
    if tier == "HIGH" and balance >= 500:
        return "PRIORITY_OUTREACH"
    if tier == "HIGH":
        return "STANDARD_OUTREACH"
    if tier == "MEDIUM" and balance >= 1_000:
        return "SCHEDULED_CALL"
    if tier == "MEDIUM":
        return "SEND_STATEMENT"
    if balance >= 5_000:
        return "FINAL_NOTICE_THEN_AGENCY"
    return "LOW_COST_COLLECTION"
