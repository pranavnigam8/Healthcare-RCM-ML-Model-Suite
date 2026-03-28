"""
P2P v2 Scoring
score_for_mlwb() — MLWB entry point accepting raw Celonis DataFrames.
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from datetime import date

warnings.filterwarnings("ignore")

from config import (
    AR_MASTER_RENAME, TRANS_RENAME,
    ARTIFACT_DIR, DATA_DIR, get_risk_tier, get_recommended_action,
)

os.makedirs(os.path.join(DATA_DIR, "scored"), exist_ok=True)


def _load_artifacts():
    model    = joblib.load(os.path.join(ARTIFACT_DIR, "model_p2p_v2.pkl"))
    pipeline = joblib.load(os.path.join(ARTIFACT_DIR, "encoder_p2p_v2.pkl"))
    return model, pipeline


def _compute_psi(train_scores, score_scores, n_bins=10) -> float:
    bins  = np.linspace(0, 1, n_bins + 1)
    t_pct = np.histogram(train_scores, bins=bins)[0] / len(train_scores) + 1e-6
    s_pct = np.histogram(score_scores, bins=bins)[0] / len(score_scores) + 1e-6
    return float(np.sum((t_pct - s_pct) * np.log(t_pct / s_pct)))


# ── MLWB Entry Point ─────────────────────────────────────────────────────────
def score_for_mlwb(ar_master_df: pd.DataFrame,
                   transactional_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    MLWB-compatible scoring function.

    Parameters
    ----------
    ar_master_df     : DataFrame with exact Celonis 'Inventory / AR Master' column names
    transactional_df : DataFrame with exact Celonis 'Transactional / Cash' column names
                       (optional — model scores without it using zero-filled aggregates)

    Returns
    -------
    DataFrame with columns:
        account_key, propensity_score, risk_tier, recommended_action,
        expected_payment, model_version
    """
    model, pipeline = _load_artifacts()

    # Normalize AR Master columns
    df = ar_master_df.copy()
    df = df.rename(columns={k: v for k, v in AR_MASTER_RENAME.items() if k in df.columns})

    # Aggregate transactional if provided
    if transactional_df is not None:
        trans = transactional_df.copy()
        trans = trans.rename(columns={k: v for k, v in TRANS_RENAME.items() if k in trans.columns})
        if "AccountKey" in trans.columns:
            trans = trans.rename(columns={"AccountKey": "account_key"})

        pmts = trans[trans["trans_type"] == "PAYMENT"]
        agg  = pmts.groupby("account_key").agg(
            n_payments        =("trans_amt", "count"),
            total_paid_amount =("trans_amt", "sum"),
            avg_payment_amt   =("trans_amt", "mean"),
            days_since_last_trans=("trans_date", lambda x: (
                pd.Timestamp(date.today()) - pd.to_datetime(x).max()
            ).days),
            operating_center  =("operating_center", lambda x: x.mode().iloc[0] if len(x) else "UNKNOWN"),
        ).reset_index()
        df = df.merge(agg, on="account_key", how="left")

    # Run feature normalization
    df = pipeline.normalize_columns(df)

    # Score
    X          = pipeline.transform(df)
    scores     = model.predict_proba(X)[:, 1]
    tiers      = [get_risk_tier(s) for s in scores]
    ismypy_col = df.get("ismypy", pd.Series(0, index=df.index))

    results = pd.DataFrame({
        "account_key":      df["account_key"].values,
        "propensity_score": np.round(scores, 4),
        "risk_tier":        tiers,
        "recommended_action": [
            get_recommended_action(t, b, int(m))
            for t, b, m in zip(tiers,
                                df["current_balance"].fillna(0).values,
                                ismypy_col.fillna(0).values)
        ],
        "expected_payment": np.round(scores * df["current_balance"].fillna(0).values, 2),
        "model_version":    "P2P_v2",
    })

    return results


# ── Batch Score (local use / daily job) ─────────────────────────────────────
def run_batch_score(ar_master_df: pd.DataFrame,
                    transactional_df: pd.DataFrame = None) -> pd.DataFrame:
    today   = date.today().strftime("%Y%m%d")
    results = score_for_mlwb(ar_master_df, transactional_df)

    # PSI monitoring
    train_scores = np.load(os.path.join(ARTIFACT_DIR, "train_score_distribution.npy"))
    psi = _compute_psi(train_scores, results["propensity_score"].values)

    out_path = os.path.join(DATA_DIR, "scored", f"scored_accounts_{today}.csv")
    results.to_csv(out_path, index=False)

    mon_path = os.path.join(DATA_DIR, "scored", f"model_monitoring_{today}.json")
    with open(mon_path, "w") as f:
        json.dump({
            "date": today, "model": "P2P_v2",
            "n_accounts": len(results),
            "avg_score": round(float(results["propensity_score"].mean()), 4),
            "psi": round(psi, 4),
            "psi_status": "ALERT" if psi > 0.25 else "WARNING" if psi > 0.10 else "OK",
            "tier_distribution": results["risk_tier"].value_counts().to_dict(),
        }, f, indent=2)

    print(f"Scored {len(results):,} accounts | PSI={psi:.4f} → {out_path}")
    return results


if __name__ == "__main__":
    from data_generator import generate_ar_master, generate_transactional
    import numpy as np
    rng   = np.random.default_rng(99)
    ar_df = generate_ar_master(5_000, rng)
    tr_df = generate_transactional(ar_df, rng)
    res   = run_batch_score(ar_df, tr_df)
    print(res[["account_key","propensity_score","risk_tier","recommended_action"]].head(10))
