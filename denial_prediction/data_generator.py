"""
data_generator.py — Synthetic 837/835/Eligibility claim data for denial prediction.
Generates realistic pre-submission claim records with denial labels.

Key design decisions:
- Each row = one claim (not one patient)
- Only features available BEFORE submission (no post-adjudication fields)
- 835 data used only as AGGREGATED historical rates per payer/CPT/provider
- Denial reason assigned only to denied claims, based on causal feature structure
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit

warnings.filterwarnings("ignore")

from config import (
    ARTIFACTS_DIR, CPT_CATEGORIES, DATA_DIR, DENIAL_REASON_BASE_WEIGHTS,
    DENIAL_REASON_COL, DENIAL_REASONS, ICD10_CHAPTERS, MODIFIER_DENIAL_ODDS,
    MODIFIER_PROBS, MODIFIERS, N_CLAIMS, PAYERS, POS_CODES, POS_DENIAL_ODDS,
    POS_ORDINAL, RANDOM_SEED, SPECIALTIES, TARGET_COL, CLAIM_TYPE_ORDINAL,
    TARGET_DENIAL_RATE,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def generate_claims(n: int = N_CLAIMS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    print(f"Generating {n:,} synthetic pre-submission claims...")

    # ── Payer ─────────────────────────────────────────────────────────────────
    p_names  = [p[0] for p in PAYERS]
    p_ids    = [p[1] for p in PAYERS]
    p_rates  = np.array([p[2] for p in PAYERS])
    p_shares = np.array([p[3] for p in PAYERS])
    p_shares /= p_shares.sum()

    pidx            = rng.choice(len(PAYERS), size=n, p=p_shares)
    payer_name      = np.array(p_names)[pidx]
    payer_id        = np.array(p_ids)[pidx]
    payer_base_rate = p_rates[pidx]

    # ── Provider specialty ─────────────────────────────────────────────────────
    spec_names = [s[0] for s in SPECIALTIES]
    spec_odds  = np.array([s[1] for s in SPECIALTIES])
    sidx       = rng.integers(0, len(SPECIALTIES), size=n)
    specialty  = np.array(spec_names)[sidx]
    spec_denial_odds = spec_odds[sidx]

    # ── CPT category ──────────────────────────────────────────────────────────
    cpt_keys  = list(CPT_CATEGORIES.keys())
    cidx      = rng.integers(0, len(cpt_keys), size=n)
    cpt_category = np.array(cpt_keys)[cidx]
    auth_req_prob   = np.array([CPT_CATEGORIES[c]["auth_required_prob"] for c in cpt_category])
    cpt_denial_odds = np.array([CPT_CATEGORIES[c]["denial_odds"]        for c in cpt_category])
    billed_lo       = np.array([CPT_CATEGORIES[c]["billed_range"][0]    for c in cpt_category])
    billed_hi       = np.array([CPT_CATEGORIES[c]["billed_range"][1]    for c in cpt_category])
    high_auth_risk_cpt = auth_req_prob > 0.50

    # ── ICD-10 chapter ─────────────────────────────────────────────────────────
    icd_codes  = [i[0] for i in ICD10_CHAPTERS]
    icd_labels = [i[1] for i in ICD10_CHAPTERS]
    icd_lo     = np.array([i[2] for i in ICD10_CHAPTERS])
    iidx       = rng.integers(0, len(ICD10_CHAPTERS), size=n)
    icd10_chapter    = np.array(icd_codes)[iidx]
    icd_denial_odds  = icd_lo[iidx]

    # ── Place of service ──────────────────────────────────────────────────────
    pos_arr    = np.array(POS_CODES)
    pos_idx    = rng.integers(0, len(POS_CODES), size=n)
    pos_code   = pos_arr[pos_idx]
    pos_denial_odds_arr = np.array([POS_DENIAL_ODDS[p] for p in pos_code])
    pos_code_ord        = np.array([POS_ORDINAL[p]     for p in pos_code])

    # ── Claim type derived from POS ───────────────────────────────────────────
    inst_pos     = {"21", "22", "23", "31"}
    claim_type   = np.where(np.isin(pos_code, list(inst_pos)), "Institutional", "Professional")
    claim_type_ord = np.array([CLAIM_TYPE_ORDINAL[c] for c in claim_type])

    # ── Primary modifier ──────────────────────────────────────────────────────
    mod_arr    = np.array(MODIFIERS)
    midx       = rng.choice(len(MODIFIERS), size=n, p=MODIFIER_PROBS)
    primary_modifier    = mod_arr[midx]
    modifier_denial_odds = np.array([MODIFIER_DENIAL_ODDS[m] for m in primary_modifier])

    num_modifiers = rng.integers(0, 5, size=n)

    # ── Prior Authorization ───────────────────────────────────────────────────
    # Medicare/TRICARE require auth less often; Medicaid/commercial vary by CPT
    medicare_mask  = payer_name == "CMS-Medicare"
    tricare_mask   = payer_name == "TRICARE"
    govt_discount  = np.where(medicare_mask | tricare_mask, 0.5, 1.0)

    auth_required  = rng.random(n) < (auth_req_prob * govt_discount)
    auth_obtained  = np.where(auth_required, rng.random(n) < 0.81, False)
    auth_expired   = np.where(auth_obtained, rng.random(n) < 0.05, False)
    auth_dx_mismatch = np.where(auth_obtained & ~auth_expired, rng.random(n) < 0.07, False)
    auth_gap       = auth_required & ~auth_obtained

    # Days until auth expiry: -99 = no auth; negative = expired
    days_until_auth_expiry = np.where(
        auth_obtained,
        rng.integers(-15, 200, size=n).astype(float),
        -99.0,
    )

    # ── Eligibility ───────────────────────────────────────────────────────────
    eligibility_verified  = rng.random(n) < 0.86
    # Coverage more likely active if eligibility was verified
    coverage_active       = np.where(
        eligibility_verified,
        rng.random(n) < 0.97,
        rng.random(n) < 0.78,
    )
    coordination_of_benefits = rng.random(n) < 0.11
    deductible_remaining      = rng.uniform(0, 6000, size=n)
    oop_remaining             = rng.uniform(0, 9000, size=n)
    days_coverage_remaining   = rng.integers(-45, 400, size=n)
    coverage_gap              = days_coverage_remaining < 0

    # ── Claim timing ──────────────────────────────────────────────────────────
    # Pre-submission reality: 80% of claims are scored within 14 days of service.
    # Remaining 20% are aging claims approaching timely filing limits.
    fresh_days  = rng.integers(0, 15, size=n)
    aging_days  = rng.integers(15, 120, size=n)
    is_fresh    = rng.random(n) < 0.80
    days_since_service  = np.where(is_fresh, fresh_days, aging_days)
    days_to_submission  = np.minimum(rng.integers(0, 30, size=n), days_since_service)
    month_of_service    = rng.integers(1, 13, size=n)
    # Payers typically have 90-day or 180-day timely filing limits
    timely_filing_risk  = days_since_service > 75

    # ── Claim quality ─────────────────────────────────────────────────────────
    duplicate_claim_flag         = rng.random(n) < 0.018
    missing_required_field       = rng.random(n) < 0.035
    invalid_modifier_combination = rng.random(n) < 0.055
    referral_required            = rng.random(n) < 0.18
    referral_on_file             = np.where(referral_required, rng.random(n) < 0.86, True)

    # ── Provider ──────────────────────────────────────────────────────────────
    provider_in_network           = rng.random(n) < 0.88
    provider_credentialed         = rng.random(n) < 0.975
    new_provider_payer_relationship = rng.random(n) < 0.07

    # ── 835-derived payer/CPT/provider historical rates ───────────────────────
    # These are AGGREGATE rates from historical 835 data — not this claim's outcome
    payer_historical_denial_rate = (payer_base_rate + rng.normal(0, 0.015, n)).clip(0.01, 0.50)
    cpt_payer_denial_rate        = (payer_base_rate + cpt_denial_odds * 0.10 + rng.normal(0, 0.02, n)).clip(0.01, 0.60)
    provider_payer_denial_rate   = (payer_base_rate + spec_denial_odds * 0.05 + rng.normal(0, 0.015, n)).clip(0.01, 0.50)
    payer_first_pass_rate        = (1 - payer_base_rate + rng.normal(0, 0.02, n)).clip(0.50, 0.99)
    payer_avg_days_to_pay        = rng.integers(14, 50, size=n).astype(float)

    # ── Billed amount ─────────────────────────────────────────────────────────
    billed_amount     = rng.uniform(billed_lo, billed_hi)
    billed_amount_log = np.log1p(billed_amount)

    num_line_items = rng.integers(1, 12, size=n)
    units_billed   = rng.integers(1, 24, size=n)
    num_dx_codes   = rng.integers(1, 9, size=n)

    # ── Denial logit ──────────────────────────────────────────────────────────
    base_logit = np.log(payer_base_rate / (1 - payer_base_rate))

    logit = (
        base_logit
        + spec_denial_odds  * 0.80
        + cpt_denial_odds   * 1.00
        + icd_denial_odds   * 0.55
        + pos_denial_odds_arr * 0.45
        + modifier_denial_odds * 1.10
        # Auth — biggest driver (HFMA: 27% of denials are auth-related)
        + np.where(auth_gap,          3.0, 0)
        + np.where(auth_expired,      1.8, 0)
        + np.where(auth_dx_mismatch,  1.2, 0)
        # Eligibility
        + np.where(~coverage_active,    2.5, 0)
        + np.where(~eligibility_verified, 0.8, 0)
        + np.where(coverage_gap,        1.0, 0)
        # Claim quality
        + np.where(duplicate_claim_flag,          4.0, 0)
        + np.where(missing_required_field,         0.8, 0)
        + np.where(invalid_modifier_combination,   1.0, 0)
        + np.where(referral_required & ~referral_on_file, 0.7, 0)
        # Provider
        + np.where(~provider_in_network,   0.45, 0)
        + np.where(~provider_credentialed, 1.60, 0)
        + np.where(new_provider_payer_relationship, 0.30, 0)
        # Timing
        + np.where(days_since_service > 90,              2.2, 0)
        + np.where((days_since_service > 75) & (days_since_service <= 90), 0.6, 0)
        + np.where(days_to_submission > 60,              0.4, 0)
        # Claim complexity
        + (num_dx_codes - 3)    * 0.04
        + billed_amount_log     * 0.04
        + rng.normal(0, 0.45, n)   # irreducible noise
    )

    # ── Calibrate intercept to hit TARGET_DENIAL_RATE exactly ─────────────────
    # Binary search for constant c such that mean(expit(logit + c)) ≈ target
    from scipy.optimize import brentq
    def _err(c):
        return expit(logit + c).mean() - TARGET_DENIAL_RATE
    try:
        c_opt = brentq(_err, -10, 10)
    except ValueError:
        c_opt = 0.0
    logit = logit + c_opt

    denial_prob = expit(logit)
    denied      = (rng.random(n) < denial_prob).astype(int)

    actual_rate = denied.mean()
    print(f"  Overall denial rate  : {actual_rate*100:.1f}%  (target: 12.0%)")

    # ── Denial reason assignment (denied claims only) ──────────────────────────
    denial_reason = np.full(n, "None", dtype=object)
    denied_idx    = np.where(denied == 1)[0]
    n_denied      = len(denied_idx)

    # Build reason logits per denied claim
    rl = np.tile(np.log(DENIAL_REASON_BASE_WEIGHTS), (n_denied, 1)).astype(float)

    # Feature slices for denied claims
    _ag   = auth_gap[denied_idx].astype(float)
    _aexp = auth_expired[denied_idx].astype(float)
    _adx  = auth_dx_mismatch[denied_idx].astype(float)
    _cov  = (~coverage_active[denied_idx]).astype(float)
    _elig = (~eligibility_verified[denied_idx]).astype(float)
    _tf   = (days_since_service[denied_idx] > 90).astype(float)
    _dup  = duplicate_claim_flag[denied_idx].astype(float)
    _mod  = invalid_modifier_combination[denied_idx].astype(float)
    _miss = missing_required_field[denied_idx].astype(float)
    _icd  = icd_denial_odds[denied_idx]
    _cpt  = cpt_denial_odds[denied_idx]

    # Reason index: 0=Auth, 1=Elig, 2=Coding, 3=MedNec, 4=Timely, 5=Dup, 6=Missing, 7=NotCov
    rl[:, 0] += _ag * 3.2 + _aexp * 2.0 + _adx * 1.5
    rl[:, 1] += _cov * 3.2 + _elig * 1.8
    rl[:, 2] += _mod * 2.8
    rl[:, 3] += np.where((_icd > 0.12) & (_cpt > 0.20), 2.2, 0)
    rl[:, 4] += _tf * 3.8
    rl[:, 5] += _dup * 4.5
    rl[:, 6] += _miss * 2.2
    rl[:, 7] += np.where(_cpt < -0.10, 1.5, 0)

    reason_probs = _softmax(rl)
    reason_arr   = np.array(DENIAL_REASONS)

    sampled_reasons = np.array([
        rng.choice(reason_arr, p=reason_probs[i])
        for i in range(n_denied)
    ])
    denial_reason[denied_idx] = sampled_reasons

    print(f"  Denied claim reason distribution:")
    for r in DENIAL_REASONS:
        cnt = (denial_reason[denied_idx] == r).sum()
        print(f"    {r:<22}: {cnt:>5} ({cnt/n_denied*100:.1f}%)")

    # ── Claim / provider IDs ──────────────────────────────────────────────────
    claim_ids    = [f"CLM-{i+1:08d}"         for i in range(n)]
    patient_ids  = [f"PAT-{rng.integers(1, 200000):08d}" for _ in range(n)]
    npi_pool     = [f"NPI-{rng.integers(1000000000, 2000000000)}" for _ in range(n)]

    # ── Assemble ──────────────────────────────────────────────────────────────
    df = pd.DataFrame({
        # IDs
        "claim_id":                    claim_ids,
        "patient_id":                  patient_ids,
        "provider_npi":                npi_pool,
        # Payer
        "payer_name":                  payer_name,
        "payer_id":                    payer_id,
        # Clinical / claim structure
        "specialty":                   specialty,
        "cpt_category":                cpt_category,
        "icd10_chapter":               icd10_chapter,
        "pos_code":                    pos_code,
        "pos_code_ord":                pos_code_ord,
        "claim_type":                  claim_type,
        "claim_type_ord":              claim_type_ord,
        "primary_modifier":            primary_modifier,
        "num_modifiers":               num_modifiers,
        # Financials
        "billed_amount":               billed_amount.round(2),
        "billed_amount_log":           billed_amount_log.round(4),
        "num_line_items":              num_line_items,
        "units_billed":                units_billed,
        "num_dx_codes":                num_dx_codes,
        # Prior auth (available at claim creation)
        "auth_required":               auth_required.astype(int),
        "auth_obtained":               auth_obtained.astype(int),
        "auth_expired":                auth_expired.astype(int),
        "auth_dx_mismatch":            auth_dx_mismatch.astype(int),
        "auth_gap":                    auth_gap.astype(int),
        "days_until_auth_expiry":      days_until_auth_expiry,
        "high_auth_risk_cpt":          high_auth_risk_cpt.astype(int),
        # Eligibility (from 270/271 response)
        "eligibility_verified":        eligibility_verified.astype(int),
        "coverage_active":             coverage_active.astype(int),
        "coordination_of_benefits":    coordination_of_benefits.astype(int),
        "deductible_remaining":        deductible_remaining.round(2),
        "oop_remaining":               oop_remaining.round(2),
        "days_coverage_remaining":     days_coverage_remaining,
        "coverage_gap":                coverage_gap.astype(int),
        # Timing
        "days_since_service":          days_since_service,
        "days_to_submission":          days_to_submission,
        "month_of_service":            month_of_service,
        "timely_filing_risk":          timely_filing_risk.astype(int),
        # Claim quality
        "duplicate_claim_flag":        duplicate_claim_flag.astype(int),
        "missing_required_field":      missing_required_field.astype(int),
        "invalid_modifier_combination":invalid_modifier_combination.astype(int),
        "referral_required":           referral_required.astype(int),
        "referral_on_file":            referral_on_file.astype(int),
        # Provider
        "provider_in_network":         provider_in_network.astype(int),
        "provider_credentialed":       provider_credentialed.astype(int),
        "new_provider_payer_relationship": new_provider_payer_relationship.astype(int),
        # 835 historical aggregates (no leakage — these are backward-looking aggregates)
        "payer_historical_denial_rate": payer_historical_denial_rate.round(4),
        "cpt_payer_denial_rate":        cpt_payer_denial_rate.round(4),
        "provider_payer_denial_rate":   provider_payer_denial_rate.round(4),
        "payer_first_pass_rate":        payer_first_pass_rate.round(4),
        "payer_avg_days_to_pay":        payer_avg_days_to_pay,
        # Targets
        TARGET_COL:           denied,
        DENIAL_REASON_COL:    denial_reason,
    })

    out_path = os.path.join(DATA_DIR, "synthetic_claims_training.csv")
    df.to_csv(out_path, index=False)
    print(f"  Columns: {len(df.columns)} | Rows: {len(df):,}")
    print(f"  Saved → {out_path}")
    return df


if __name__ == "__main__":
    generate_claims()
