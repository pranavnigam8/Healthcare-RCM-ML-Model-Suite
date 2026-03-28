"""
DP v2 Data Generator
Produces synthetic data matching exact Celonis column names:
  - 835 Remittance (Claim Line Level)
  - Inventory / AR Master (Financial Class, Insurance info join)
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from scipy.special import expit, softmax
from scipy.optimize import brentq

from config import (
    TARGET_DENIAL_RATE, PAYER_DENIAL_RATES, DENIAL_REASONS,
    CARC_TO_REASON, RANDOM_STATE,
)

PAYERS       = list(PAYER_DENIAL_RATES.keys())
BILL_TYPES   = ["111", "121", "131", "141", "311", "321", "711", "811", "831"]
CLAIM_TYPES  = ["Inpatient", "Outpatient", "Professional", "Emergency"]
REV_CODES    = ["0250", "0360", "0370", "0450", "0710", "0730", "0120", "0636", "0001"]
CARC_CODES   = list(CARC_TO_REASON.keys())
RARC_CODES   = ["N130", "N56", "N265", "N378", "N4", "M127", "MA130", "N115"]
DENIAL_CATS  = ["Coding", "Authorization", "Eligibility", "Timely Filing",
                "Duplicate", "Medical Necessity", "COB"]
CLAIM_STATUS = ["PAID", "DENIED", "PARTIAL", "PENDING", "ADJUSTED"]
FIN_CLASSES  = ["Medicare", "Medicaid", "Commercial", "Self-Pay",
                "Workers Comp", "Charity", "Government"]
INS_LEVELS   = ["Primary", "Secondary", "None"]

# High-cardinality CPT codes (realistic mix)
CPT_CODES = [
    "99213", "99214", "99232", "99233", "99283", "99284",
    "93000", "71046", "80053", "85025", "36415", "99395",
    "27447", "43239", "45378", "66984", "70553", "74178",
    "99291", "99223", "99221", "99231", "99285", "92928",
]

# CPT denial risk profiles
CPT_RISK = {
    "99213": 0.08, "99214": 0.09, "99232": 0.10, "99233": 0.11,
    "99283": 0.14, "99284": 0.16, "93000": 0.07, "71046": 0.08,
    "80053": 0.06, "85025": 0.06, "36415": 0.05, "99395": 0.07,
    "27447": 0.18, "43239": 0.20, "45378": 0.17, "66984": 0.19,
    "70553": 0.15, "74178": 0.14, "99291": 0.20, "99223": 0.12,
    "99221": 0.10, "99231": 0.09, "99285": 0.17, "92928": 0.22,
}


def generate_remittance(n: int = 50_000,
                        rng: np.random.Generator = None) -> pd.DataFrame:
    """Generate 835 Remittance with exact Celonis column names."""
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)

    today  = date.today()
    n_acct = n // 3  # ~3 claim lines per account

    acct_nums  = [f"PAT{i:07d}" for i in rng.integers(0, n_acct, n)]
    payers     = rng.choice(PAYERS, n)
    cpts       = rng.choice(CPT_CODES, n)
    rev_codes  = rng.choice(REV_CODES, n)
    bill_types = rng.choice(BILL_TYPES, n, p=[0.20, 0.12, 0.08, 0.05, 0.18,
                                                0.10, 0.08, 0.10, 0.09])
    claim_types= rng.choice(CLAIM_TYPES, n, p=[0.25, 0.40, 0.25, 0.10])
    bill_seqs  = rng.choice([1, 2, 3], n, p=[0.70, 0.25, 0.05])
    fin_classes= rng.choice(FIN_CLASSES, n, p=[0.28, 0.20, 0.22, 0.15,
                                                 0.05, 0.05, 0.05])
    ins_levels = rng.choice(INS_LEVELS, n, p=[0.60, 0.25, 0.15])

    # Charges
    total_charge = np.round(np.exp(rng.normal(6.5, 1.0, n)).clip(50, 100_000), 2)
    line_charge  = np.round(total_charge * rng.uniform(0.15, 1.0, n), 2)

    # Dates
    days_back_admit = np.where(rng.random(n) < 0.80,
                               rng.integers(1, 15, n),
                               rng.integers(15, 120, n))
    admit_dates = [today - timedelta(int(d)) for d in days_back_admit]
    los_days    = rng.integers(0, 15, n)
    disch_dates = [a + timedelta(int(l)) for a, l in zip(admit_dates, los_days)]
    resp_days   = rng.integers(14, 90, n)
    resp_dates  = [a + timedelta(int(r)) for a, r in zip(admit_dates, resp_days)]
    file_dates  = [today - timedelta(int(rng.integers(1, 30))) for _ in range(n)]

    # Patient responsibility components
    coins_amt   = np.round(line_charge * rng.uniform(0, 0.20, n), 2)
    copay_amt   = np.round(rng.choice([0, 25, 50, 100, 150, 250], n,
                                       p=[0.50, 0.15, 0.15, 0.10, 0.05, 0.05]).astype(float), 2)
    med_coins   = np.where(payers == "Medicare",
                           np.round(line_charge * 0.20, 2), 0.0)
    med_ded     = np.where(payers == "Medicare",
                           np.round(rng.uniform(0, 226, n), 2), 0.0)
    pat_resp    = np.round(coins_amt + copay_amt + med_coins + med_ded, 2)

    # Build logit for denial (before calibration)
    cpt_risk  = np.array([CPT_RISK.get(c, 0.10) for c in cpts])
    payer_risk= np.array([PAYER_DENIAL_RATES.get(p, 0.12) for p in payers])
    aging_flag= (days_back_admit > 90).astype(float)

    logit = (
        np.log(cpt_risk / (1 - cpt_risk))
        + np.log(payer_risk / (1 - payer_risk))
        + 0.8 * aging_flag
        + 0.4 * (bill_seqs > 1).astype(float)
        + rng.normal(0, 0.6, n)
    )

    # Calibrate to TARGET_DENIAL_RATE with brentq
    def _rate(intercept):
        return expit(logit + intercept).mean() - TARGET_DENIAL_RATE

    intercept   = brentq(_rate, -10, 10)
    deny_probs  = expit(logit + intercept)
    denied_flag = (rng.random(n) < deny_probs).astype(bool)

    # Assign CARC / denial category / reason to denied claims
    reason_logits = np.zeros((n, len(DENIAL_REASONS)))
    reason_logits[:, 0] += 2.0 * (cpt_risk > 0.15).astype(float)  # Coding
    reason_logits[:, 1] += 1.5 * (np.isin(cpts, ["27447","43239","45378","66984","92928"])).astype(float)  # Auth
    reason_logits[:, 2] += 2.0 * aging_flag                         # Timely Filing
    reason_logits[:, 4] += 0.8                                       # Missing Info baseline
    reason_logits[:, 6] += 0.5 * (bill_seqs > 1).astype(float)     # COB
    reason_logits += rng.normal(0, 0.5, (n, len(DENIAL_REASONS)))
    reason_probs  = softmax(reason_logits, axis=1)
    reasons       = np.array([
        np.random.choice(DENIAL_REASONS, p=reason_probs[i])
        for i in range(n)
    ])

    # Reverse-map reason to CARC code
    reason_to_carcs = {}
    for carc, reason in CARC_TO_REASON.items():
        reason_to_carcs.setdefault(reason, []).append(carc)

    carc_codes = np.where(denied_flag,
                          [rng.choice(reason_to_carcs.get(r, ["CO-16"])) for r in reasons],
                          None)
    rarc_codes = np.where(denied_flag,
                          rng.choice(RARC_CODES, n),
                          None)
    denial_cats= np.where(denied_flag,
                          rng.choice(DENIAL_CATS, n),
                          None)

    # Payment amounts
    approved_amt = np.where(denied_flag, 0.0,
                            np.round(line_charge * rng.uniform(0.60, 1.0, n), 2))
    ins_payment  = np.where(denied_flag, 0.0,
                            np.round(approved_amt - pat_resp.clip(0, approved_amt), 2))
    denied_amt   = np.where(denied_flag, line_charge, 0.0)
    remit_line_paid = np.where(denied_flag, 0.0,
                               np.round(ins_payment * rng.uniform(0.95, 1.0, n), 2))

    df = pd.DataFrame({
        "PatAcctNum":                 acct_nums,
        "Line Charge":                line_charge,
        "Total Charge":               total_charge,
        "Denied Charge Amount":       denied_amt,
        "Remit Line Charge":          line_charge,
        "Total Approved Amount":      approved_amt,
        "Bill Type":                  bill_types,
        "Claim Type":                 claim_types,
        "Payor Name":                 payers,
        "Rev Code":                   rev_codes,
        "Admit Date":                 admit_dates,
        "Discharge Date":             disch_dates,
        "Claim Number":               [f"CLM{i:08d}" for i in range(n)],
        "Claim Status Type":          np.where(denied_flag, "DENIED",
                                               rng.choice(["PAID","PARTIAL","ADJUSTED"], n)),
        "Remit Line Paid":            remit_line_paid,
        "Hcpcs Cpt":                  cpts,
        "Denial Category":            denial_cats,
        "Denial Carc Code":           carc_codes,
        "Denial Rarc Code":           rarc_codes,
        "Remit Calc Coins Amt":       coins_amt,
        "Remit Calc Copay Amt":       copay_amt,
        "Remit Medicare Coinsurance": med_coins,
        "Remit Medicare Deductible":  med_ded,
        "Date Of Payor Response":     resp_dates,
        "Insurance Payment Amount":   ins_payment,
        "Patient Responsibility":     pat_resp,
        "Attending Physician Name Id":[f"NPI{rng.integers(1000000000, 9999999999)}" for _ in range(n)],
        "Billing Sequence":           [str(s) for s in bill_seqs],
        "Guarantor Id":               [f"GUAR{rng.integers(10000, 99999)}" for _ in range(n)],
        "Pb Charge Etr":              np.round(total_charge * rng.uniform(0.4, 0.9, n), 2),
        "FileName":                   [f"835_{fd.strftime('%Y%m%d')}.edi" for fd in file_dates],
        "ParentCompanyKey":           rng.choice(["HS-A", "HS-B", "REG-C"], n),
        "FileDate":                   file_dates,
        # AR Master join fields (would come from join in Celonis)
        # stored in snake_case so training pipeline can use them directly
        "financial_class":            fin_classes,
        "insurance_level_1":          ins_levels,
        "days_since_service":         days_back_admit,  # computed field
    })

    return df


def generate_training_dataset(n: int = 50_000) -> pd.DataFrame:
    """
    Full training dataset with renamed columns + derived features + targets.
    """
    from config import REMIT_RENAME
    rng = np.random.default_rng(RANDOM_STATE)
    df  = generate_remittance(n, rng)

    # Rename to snake_case
    df = df.rename(columns={k: v for k, v in REMIT_RENAME.items() if k in df.columns})

    today = pd.Timestamp(date.today())

    # Derived features
    df["los"]              = (pd.to_datetime(df["discharge_date"]) - pd.to_datetime(df["admit_date"])).dt.days.clip(0, 60).fillna(0)
    df["days_to_response"] = (pd.to_datetime(df["date_of_payor_response"]) - pd.to_datetime(df["admit_date"])).dt.days.clip(0, 180).fillna(60)
    df["charge_approval_ratio"]   = (df["total_approved_amount"] / df["total_charge"].replace(0, np.nan)).fillna(0).clip(0, 1)
    df["patient_liability_ratio"] = (df["patient_responsibility"] / df["total_charge"].replace(0, np.nan)).fillna(0).clip(0, 1)
    df["billing_sequence_num"]    = pd.to_numeric(df["billing_sequence"], errors="coerce").fillna(1)
    df["is_medicare"]             = (df["payor_name"] == "Medicare").astype(int)
    df["is_inpatient"]            = df["bill_type"].str.startswith("1").fillna(False).astype(int)
    df["is_secondary_billing"]    = (df["billing_sequence_num"] > 1).astype(int)
    df["has_patient_responsibility"] = (df["patient_responsibility"] > 0).astype(int)

    # Targets
    df["denied_flag"]   = (df["denied_charge_amount"] > 0).astype(int)
    df["denial_reason"] = df["denial_carc_code"].map(CARC_TO_REASON).fillna("Unknown")

    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = generate_training_dataset(50_000)
    print(f"Generated {len(df):,} claims | Denial rate: {df['denied_flag'].mean():.1%}")
    df.to_csv("data/synthetic_claims_training.csv", index=False)
    print("Saved → data/synthetic_claims_training.csv")
