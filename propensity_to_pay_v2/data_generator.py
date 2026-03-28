"""
P2P v2 Data Generator
Produces synthetic data matching exact Celonis column names:
  - Inventory / AR Master (one row per account)
  - Transactional / Cash  (multiple rows per account)
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from scipy.special import expit
from scipy.optimize import brentq

RANDOM_STATE     = 42
TARGET_PAID_RATE = 0.22   # realistic self-pay recovery rate

FINANCIAL_CLASSES = ["Self-Pay", "Medicare", "Medicaid", "Commercial",
                     "Workers Comp", "Charity", "Government"]

INSURANCE_NAMES = ["Medicare", "Medicaid", "Aetna", "BCBS", "United Healthcare",
                   "Cigna", "Humana", "Tricare", "Uninsured", "Molina", "Centene"]

INSURANCE_LEVELS = ["Primary", "Secondary", "None"]
STATUS_CODES     = ["A", "PP", "BD", "HOLD", "ADJ", "PEND", "CLOSE"]
STATUS_LEVELS    = ["01", "02", "03", "04", "05", "06"]
PROJECT_TYPES    = ["BAL", "SELF", "INS", "GOVT", "WCOMP", "CHARITY"]
OPERATING_CTRS   = ["OC-EAST", "OC-WEST", "OC-CENTRAL", "OC-SOUTH", "OC-NORTH"]
TRANS_TYPES      = ["PAYMENT", "ADJUSTMENT", "CREDIT", "CHARGE", "REVERSAL"]
TRANS_CODES      = ["P001", "P002", "ADJ01", "CR01", "CH01", "REV01"]
CLIENTS          = ["HOSP-01", "HOSP-02", "CLINIC-03", "PHY-04", "HOSP-05"]
PARENT_COS       = ["HealthSystem-A", "HealthSystem-B", "Regional-C"]


def generate_ar_master(n: int = 50_000, rng: np.random.Generator = None) -> pd.DataFrame:
    """Generate Inventory / AR Master with exact Celonis column names."""
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)

    today = date.today()

    # balances
    adj_placement = np.round(np.exp(rng.normal(7.0, 1.2, n)).clip(50, 80_000), 2)
    current_bal   = np.round(adj_placement * rng.uniform(0.3, 1.0, n), 2)
    total_charges = np.round(adj_placement * rng.uniform(1.0, 3.5, n), 2)
    all_ins_bal   = np.round(np.where(
        rng.random(n) < 0.60,
        total_charges * rng.uniform(0.0, 0.80, n),
        0.0
    ), 2)
    total_collected = np.round(adj_placement * rng.uniform(0.0, 0.45, n), 2)
    total_commission = np.round(total_collected * rng.uniform(0.10, 0.25, n), 2)

    # dates
    days_ago_assign    = rng.integers(10, 730, n)
    days_ago_action    = rng.integers(1,  365, n)
    days_ago_col_act   = rng.integers(1,  300, n)
    days_ago_status    = rng.integers(1,  200, n)
    days_ago_last_pay  = rng.integers(1,  500, n)
    has_payment        = rng.random(n) < 0.40

    assign_dates    = [today - timedelta(int(d)) for d in days_ago_assign]
    action_dates    = [today - timedelta(int(d)) for d in days_ago_action]
    col_act_dates   = [today - timedelta(int(d)) for d in days_ago_col_act]
    status_dates    = [today - timedelta(int(d)) for d in days_ago_status]
    last_pay_dates  = [today - timedelta(int(d)) if hp else None
                       for d, hp in zip(days_ago_last_pay, has_payment)]
    last_manl_dates = [today - timedelta(int(rng.integers(1, 60))) for _ in range(n)]
    last_auto_dates = [today - timedelta(int(rng.integers(1, 30))) for _ in range(n)]
    next_work_dates = [today + timedelta(int(rng.integers(1, 30))) for _ in range(n)]
    first_work_dates= [today - timedelta(int(d - rng.integers(0, 30))) for d in days_ago_assign]
    last_work_dates = [today - timedelta(int(rng.integers(1, 90))) for _ in range(n)]
    admit_dates     = [today - timedelta(int(rng.integers(30, 400))) for _ in range(n)]
    disch_dates     = [a + timedelta(int(rng.integers(1, 20))) for a in admit_dates]

    fin_classes    = rng.choice(FINANCIAL_CLASSES, n,
                                p=[0.30, 0.25, 0.18, 0.15, 0.05, 0.04, 0.03])
    ins_names      = rng.choice(INSURANCE_NAMES, n)
    ins_levels     = rng.choice(INSURANCE_LEVELS, n, p=[0.55, 0.25, 0.20])
    status_codes   = rng.choice(STATUS_CODES, n,
                                p=[0.45, 0.15, 0.12, 0.10, 0.10, 0.05, 0.03])
    status_l1      = rng.choice(STATUS_LEVELS, n)
    status_l2      = rng.choice(STATUS_LEVELS, n)
    status_l3      = rng.choice(STATUS_LEVELS, n)
    proj_types     = rng.choice(PROJECT_TYPES, n)
    desk_numbers   = rng.integers(1, 25, n)
    manl_work_cnt  = rng.integers(0, 40, n)
    ismydn         = (rng.random(n) < 0.08).astype(int)
    ismypy         = (rng.random(n) < 0.15).astype(int)
    ismynr         = (rng.random(n) < 0.12).astype(int)
    has_gen_enq    = rng.random(n) < 0.20
    has_hi_pri     = rng.random(n) < 0.10
    has_secondary  = rng.random(n) < 0.30
    client_codes   = rng.choice(CLIENTS, n)
    parent_cos     = rng.choice(PARENT_COS, n)

    df = pd.DataFrame({
        "Account Key":              [f"ACK{i:06d}" for i in range(n)],
        "Debtor Number":            [f"DBT{i:06d}" for i in range(n)],
        "Client Code":              client_codes,
        "Project Type Code":        proj_types,
        "Parent Company":           parent_cos,
        "Client Name":              [f"Client {c}" for c in client_codes],
        "Packet Number":            [f"PKT{rng.integers(1000, 9999)}" for _ in range(n)],
        "Insurance Name":           ins_names,
        "Insurance Level 1":        ins_levels,
        "Assign Date":              assign_dates,
        "Last Action Date":         action_dates,
        "Last Col Activity Date":   col_act_dates,
        "Last Status Change Date":  status_dates,
        "RSStatusChgDate":          status_dates,
        "Admit Date":               admit_dates,
        "Discharge Date":           disch_dates,
        "Current Balance":          current_bal,
        "Adj Placement Amount":     adj_placement,
        "Status Code":              status_codes,
        "Description":              [f"Desc {s}" for s in status_codes],
        "First Work Date":          first_work_dates,
        "Last Work Date":           last_work_dates,
        "Next Work Date":           next_work_dates,
        "Last Payment Date":        last_pay_dates,
        "Last Auto Work":           last_auto_dates,
        "Last Manl Work":           last_manl_dates,
        "Manl Work Count":          manl_work_cnt,
        "Detail Seq Num By Month":  rng.integers(1, 12, n),
        "General Enquire Request":  [f"GEQ{i}" if hp else None for i, hp in enumerate(has_gen_enq)],
        "General Enquire Response": [f"GER{i}" if hp else None for i, hp in enumerate(has_gen_enq)],
        "High Priority Request":    [f"HPR{i}" if hp else None for i, hp in enumerate(has_hi_pri)],
        "High Priority Response":   [f"HPRS{i}" if hp else None for i, hp in enumerate(has_hi_pri)],
        "Adj Request":              [f"ADJ{i}" if rng.random() < 0.10 else None for i in range(n)],
        "Adj Rev Complete":         [f"ARC{i}" if rng.random() < 0.08 else None for i in range(n)],
        "Financial Class":          fin_classes,
        "Status Level 1":           status_l1,
        "Status Level 2":           status_l2,
        "Status Level 3":           status_l3,
        "Desk Number":              desk_numbers,
        "All Ins Bal":              all_ins_bal,
        "Ismydn":                   ismydn,
        "Ismypy":                   ismypy,
        "Ismynr":                   ismynr,
        "Total Commission":         total_commission,
        "Total Collected":          total_collected,
        "Total Charges":            total_charges,
        "PRIMARY INV":              ins_names,
        "SECONDARY INV":            [rng.choice(INSURANCE_NAMES) if s else None
                                     for s in has_secondary],
    })
    return df


def generate_transactional(ar_master_df: pd.DataFrame,
                            rng: np.random.Generator = None) -> pd.DataFrame:
    """Generate Transactional / Cash rows (multiple per account)."""
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE + 1)

    today  = date.today()
    rows   = []
    accts  = ar_master_df["Account Key"].tolist()
    dbtrs  = ar_master_df["Debtor Number"].tolist()
    bals   = ar_master_df["Current Balance"].tolist()
    clients= ar_master_df["Client Code"].tolist()
    ocs    = rng.choice(OPERATING_CTRS, len(accts))

    trans_id = 0
    for i, (ack, dbt, bal, cli, oc) in enumerate(zip(accts, dbtrs, bals, clients, ocs)):
        n_trans = rng.integers(1, 8)
        for _ in range(n_trans):
            ttype = rng.choice(TRANS_TYPES, p=[0.40, 0.25, 0.15, 0.15, 0.05])
            high  = max(float(bal) + 1, 51.0)
            amt   = round(float(rng.uniform(50, min(high, 5_000))), 2) if bal > 0 else round(float(rng.uniform(10, 200)), 2)
            if ttype in ("ADJUSTMENT", "REVERSAL"):
                amt = -amt
            days_back = rng.integers(1, 365)
            tdate = today - timedelta(int(days_back))
            rows.append({
                "DebtorNumber":    dbt,
                "TransDate":       tdate,
                "TransPostedDate": tdate + timedelta(int(rng.integers(0, 3))),
                "RptPeriod":       tdate.strftime("%Y-%m"),
                "CommissionAmt":   round(abs(amt) * rng.uniform(0.10, 0.22), 2),
                "TransAmt":        amt,
                "TransType":       ttype,
                "SourceSystem":    rng.choice(["EPIC", "MEDITECH", "CERNER"]),
                "ClientCode":      cli,
                "OperatingCenter": oc,
                "Pri Inv":         rng.choice(INSURANCE_NAMES),
                "Sec Inv":         rng.choice(INSURANCE_NAMES) if rng.random() < 0.3 else None,
                "ParentCompany":   rng.choice(PARENT_COS),
                "DeskNo":          rng.integers(1, 25),
                "PostedBy":        f"USER{rng.integers(100, 999)}",
                "ReceivedFrom":    rng.choice(["PATIENT", "INSURANCE", "GUARANTOR"]),
                "TransID":         f"TRN{trans_id:08d}",
                "TransCode":       rng.choice(TRANS_CODES),
                "Source":          rng.choice(["MANUAL", "AUTO", "EDI"]),
                "AccountKey":      ack,
            })
            trans_id += 1

    return pd.DataFrame(rows)


def _build_target(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Logit-based target construction locked to TARGET_PAID_RATE."""
    n = len(df)
    fin_risk = df["financial_class"].map({
        "Commercial": 0.6, "Medicare": 0.2, "Medicaid": 0.0,
        "Workers Comp": 0.4, "Charity": -1.2, "Government": 0.1,
        "Self-Pay": -0.3,
    }).fillna(0.0).values

    logit = (
        fin_risk
        - 0.4  * np.log1p(df["current_balance"].values / 1_000)
        + 0.8  * df["collection_rate"].values
        + 1.2  * (df["n_payments"].values > 0).astype(float)
        + 0.5  * df["payment_frequency"].values.clip(0, 5)
        - 0.6  * df["ismynr"].values
        - 0.4  * (df["days_since_assign"].values / 180).clip(0, 3)
        + 0.3  * df["has_general_enquiry"].values
        + rng.normal(0, 0.5, n)
    )

    def _rate(intercept):
        return expit(logit + intercept).mean() - TARGET_PAID_RATE

    intercept = brentq(_rate, -10, 10)
    probs = expit(logit + intercept)
    return (rng.random(n) < probs).astype(int)


def generate_training_dataset(n_accounts: int = 50_000) -> pd.DataFrame:
    """
    Full training dataset:
    - AR Master + Transactional merged and feature-engineered
    - Returns DataFrame with snake_case columns + paid_flag target
    """
    rng = np.random.default_rng(RANDOM_STATE)
    today = date.today()

    ar_df    = generate_ar_master(n_accounts, rng)
    trans_df = generate_transactional(ar_df, rng)

    # Aggregate Transactional to account level
    payments = trans_df[trans_df["TransType"] == "PAYMENT"].copy()
    agg = payments.groupby("AccountKey").agg(
        n_payments       =("TransAmt", "count"),
        total_paid_amount=("TransAmt", "sum"),
        avg_payment_amt  =("TransAmt", "mean"),
        last_trans_date  =("TransDate", "max"),
        operating_center =("OperatingCenter", lambda x: x.mode().iloc[0]),
    ).reset_index().rename(columns={"AccountKey": "Account Key"})

    merged = ar_df.merge(agg, on="Account Key", how="left")
    merged["n_payments"]        = merged["n_payments"].fillna(0).astype(int)
    merged["total_paid_amount"] = merged["total_paid_amount"].fillna(0.0)
    merged["avg_payment_amt"]   = merged["avg_payment_amt"].fillna(0.0)
    merged["operating_center"]  = merged["operating_center"].fillna("OC-UNKNOWN")
    merged["last_trans_date"]   = merged["last_trans_date"].fillna(
        pd.Timestamp(today - timedelta(365))
    )

    # Rename to snake_case
    from config import AR_MASTER_RENAME
    merged = merged.rename(columns=AR_MASTER_RENAME)

    # Derived numeric features
    def _days(col, ref=today):
        s = pd.to_datetime(merged[col], errors="coerce")
        return (pd.Timestamp(ref) - s).dt.days.clip(0, 9999).fillna(9999)

    merged["days_since_assign"]           = _days("assign_date")
    merged["days_since_last_action"]      = _days("last_action_date")
    merged["days_since_last_col_activity"]= _days("last_col_activity_date")
    merged["days_since_last_payment"]     = _days("last_payment_date")
    merged["days_since_last_trans"]       = (
        pd.Timestamp(today) - pd.to_datetime(merged["last_trans_date"])
    ).dt.days.clip(0, 9999).fillna(9999)

    merged["collection_rate"]          = (merged["total_collected"] / merged["adj_placement_amount"].replace(0, np.nan)).fillna(0).clip(0, 1)
    merged["balance_to_placement_ratio"]= (merged["current_balance"]  / merged["adj_placement_amount"].replace(0, np.nan)).fillna(1).clip(0, 2)
    merged["ins_coverage_ratio"]        = (merged["all_ins_bal"]       / merged["total_charges"].replace(0, np.nan)).fillna(0).clip(0, 1)
    merged["payment_frequency"]         = (merged["n_payments"] / merged["days_since_assign"].replace(0, np.nan)).fillna(0).clip(0, 1)

    # Binary flags
    merged["has_secondary_insurance"] = merged["secondary_inv"].notna().astype(int)
    merged["has_general_enquiry"]     = merged["general_enquire_request"].notna().astype(int)
    merged["has_high_priority"]       = merged["high_priority_request"].notna().astype(int)
    merged["ismydn"] = merged["ismydn"].astype(int)
    merged["ismypy"] = merged["ismypy"].astype(int)
    merged["ismynr"] = merged["ismynr"].astype(int)

    # Target
    merged["paid_flag"] = _build_target(merged, rng)

    return merged


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = generate_training_dataset(50_000)
    print(f"Generated {len(df):,} accounts | Paid rate: {df['paid_flag'].mean():.1%}")
    df.to_csv("data/synthetic_training_data.csv", index=False)
    print("Saved → data/synthetic_training_data.csv")
