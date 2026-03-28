"""
DP v2 Scoring
score_for_mlwb() — MLWB entry point accepting raw Celonis DataFrames.
"""

import os, json, pickle, warnings
import numpy as np
import pandas as pd
from datetime import date

warnings.filterwarnings("ignore")

from config import (
    REMIT_RENAME, AR_JOIN_RENAME,
    ARTIFACT_DIR, DATA_DIR,
    get_denial_risk_tier, get_recommended_action,
)

os.makedirs(os.path.join(DATA_DIR, "scored"), exist_ok=True)


def _load_artifacts():
    with open(os.path.join(ARTIFACT_DIR, "model_denial_binary_v2.pkl"), "rb") as f:
        model_binary = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "model_denial_reason_v2.pkl"), "rb") as f:
        model_reason = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "encoder_denial_v2.pkl"), "rb") as f:
        pipeline = pickle.load(f)
    return model_binary, model_reason, pipeline


def _compute_psi(train_scores, score_scores, n_bins=10) -> float:
    bins  = np.linspace(0, 1, n_bins + 1)
    t_pct = np.histogram(train_scores, bins=bins)[0] / len(train_scores) + 1e-6
    s_pct = np.histogram(score_scores, bins=bins)[0] / len(score_scores) + 1e-6
    return float(np.sum((t_pct - s_pct) * np.log(t_pct / s_pct)))


# ── MLWB Entry Point ─────────────────────────────────────────────────────────
def score_for_mlwb(remittance_df: pd.DataFrame,
                   ar_master_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    MLWB-compatible scoring function.

    Parameters
    ----------
    remittance_df : DataFrame with exact Celonis '835 Remittance' column names
    ar_master_df  : DataFrame with Celonis 'Inventory / AR Master' columns
                    (optional — provides Financial Class & Insurance Level 1)

    Returns
    -------
    DataFrame with columns:
        claim_number, pat_acct_num, denial_probability, denial_risk_tier,
        recommended_action, top_denial_reason, top_denial_reason_prob,
        denied_charge_at_risk, model_version
    """
    model_binary, model_reason, pipeline = _load_artifacts()

    # Normalize columns
    df = pipeline.normalize_columns(remittance_df.copy(), ar_master_df)

    # Score all claims
    X           = pipeline.transform(df)
    deny_probs  = model_binary.predict_proba(X)[:, 1]
    tiers       = [get_denial_risk_tier(p) for p in deny_probs]

    # Days since service for action recommendation
    admit_dates = pd.to_datetime(df.get("admit_date"), errors="coerce")
    days_since  = (pd.Timestamp(date.today()) - admit_dates).dt.days.fillna(0).astype(int)

    actions = [
        get_recommended_action(t, days_since=int(d))
        for t, d in zip(tiers, days_since)
    ]

    # Run reason model on MEDIUM+ claims only (saves compute)
    top_reason      = [""] * len(df)
    top_reason_prob = [0.0] * len(df)
    medium_mask     = np.array([t in ("HIGH", "MEDIUM") for t in tiers])
    if medium_mask.sum() > 0:
        reasons = model_reason.predict_reasons(X[medium_mask], top_k=1)
        idxs    = np.where(medium_mask)[0]
        for i, reason_list in zip(idxs, reasons):
            top_reason[i]      = reason_list[0][0]
            top_reason_prob[i] = round(float(reason_list[0][1]), 4)

    total_charge_col = df.get("total_charge", pd.Series(0.0, index=df.index))

    results = pd.DataFrame({
        "claim_number":          df.get("claim_number", pd.Series([f"CLM{i}" for i in range(len(df))], index=df.index)).values,
        "pat_acct_num":          df.get("pat_acct_num", pd.Series([""] * len(df), index=df.index)).values,
        "denial_probability":    np.round(deny_probs, 4),
        "denial_risk_tier":      tiers,
        "recommended_action":    actions,
        "top_denial_reason":     top_reason,
        "top_denial_reason_prob":top_reason_prob,
        "denied_charge_at_risk": np.round(deny_probs * total_charge_col.values, 2),
        "model_version":         "DP_v2",
    })

    return results


# ── Batch Score (local / daily job) ──────────────────────────────────────────
def run_batch_score(remittance_df: pd.DataFrame,
                    ar_master_df: pd.DataFrame = None) -> pd.DataFrame:
    today   = date.today().strftime("%Y%m%d")
    results = score_for_mlwb(remittance_df, ar_master_df)

    train_scores = np.load(os.path.join(ARTIFACT_DIR, "train_score_distribution.npy"))
    psi = _compute_psi(train_scores, results["denial_probability"].values)

    out_path = os.path.join(DATA_DIR, "scored", f"scored_claims_{today}.csv")
    results.to_csv(out_path, index=False)

    mon_path = os.path.join(DATA_DIR, "scored", f"model_monitoring_{today}.json")
    with open(mon_path, "w") as f:
        json.dump({
            "date": today, "model": "DP_v2",
            "n_claims": len(results),
            "avg_denial_prob": round(float(results["denial_probability"].mean()), 4),
            "psi": round(psi, 4),
            "psi_status": "ALERT" if psi > 0.25 else "WARNING" if psi > 0.10 else "OK",
            "tier_distribution": results["denial_risk_tier"].value_counts().to_dict(),
            "top_reasons": results["top_denial_reason"].value_counts().head(5).to_dict(),
        }, f, indent=2)

    print(f"Scored {len(results):,} claims | PSI={psi:.4f} → {out_path}")
    return results


if __name__ == "__main__":
    from data_generator import generate_remittance
    import numpy as np
    rng = np.random.default_rng(88)
    rem_df = generate_remittance(5_000, rng)
    res    = run_batch_score(rem_df)
    print(res[["claim_number","denial_probability","denial_risk_tier",
               "recommended_action","top_denial_reason"]].head(10))
