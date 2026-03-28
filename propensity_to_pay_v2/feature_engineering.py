"""
P2P v2 Feature Engineering
Accepts DataFrames with exact Celonis column names OR pre-normalized snake_case.
MLWB-compatible: call transform(df) with raw Celonis export.
"""

import os, joblib, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from datetime import date

warnings.filterwarnings("ignore")

from config import (
    AR_MASTER_RENAME, TRANS_RENAME,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES, ALL_FEATURES,
    ARTIFACT_DIR,
)


class PropensityFeaturePipelineV2:
    """
    Two-step pipeline:
      1. normalize_columns()  – rename Celonis → snake_case, compute derived cols
      2. fit_transform() / transform() – target encode + scale
    """

    def __init__(self):
        self.target_encoders: dict  = {}
        self.scaler: StandardScaler = StandardScaler()
        self.fitted: bool           = False
        self.feature_names: list    = ALL_FEATURES

    # ── Public interface ─────────────────────────────────────────────────────
    def normalize_columns(self, df: pd.DataFrame,
                          trans_agg: pd.DataFrame = None) -> pd.DataFrame:
        """
        Rename Celonis column names to snake_case and compute derived features.
        If trans_agg is provided it should be a pre-aggregated transactional
        summary keyed on 'account_key' (or 'AccountKey').
        """
        df = df.copy()

        # Rename if Celonis-style columns present
        df = df.rename(columns={k: v for k, v in AR_MASTER_RENAME.items() if k in df.columns})

        # Merge transactional aggregates if provided
        if trans_agg is not None:
            trans_agg = trans_agg.rename(columns={k: v for k, v in TRANS_RENAME.items()
                                                   if k in trans_agg.columns})
            if "AccountKey" in trans_agg.columns:
                trans_agg = trans_agg.rename(columns={"AccountKey": "account_key"})
            df = df.merge(trans_agg, on="account_key", how="left")
            df["n_payments"]        = df.get("n_payments", pd.Series(0, index=df.index)).fillna(0).astype(int)
            df["total_paid_amount"] = df.get("total_paid_amount", pd.Series(0.0, index=df.index)).fillna(0.0)
            df["avg_payment_amt"]   = df.get("avg_payment_amt", pd.Series(0.0, index=df.index)).fillna(0.0)
            df["operating_center"]  = df.get("operating_center", pd.Series("UNKNOWN", index=df.index)).fillna("UNKNOWN")
            df["days_since_last_trans"] = df.get("days_since_last_trans", pd.Series(999, index=df.index)).fillna(999)
        else:
            for col, default in [("n_payments", 0), ("total_paid_amount", 0.0),
                                  ("avg_payment_amt", 0.0), ("days_since_last_trans", 999),
                                  ("operating_center", "UNKNOWN"), ("payment_frequency", 0.0)]:
                if col not in df.columns:
                    df[col] = default

        # Derived date features
        today = pd.Timestamp(date.today())
        for raw_col, out_col in [
            ("assign_date",           "days_since_assign"),
            ("last_action_date",      "days_since_last_action"),
            ("last_col_activity_date","days_since_last_col_activity"),
            ("last_payment_date",     "days_since_last_payment"),
        ]:
            if raw_col in df.columns:
                df[out_col] = (today - pd.to_datetime(df[raw_col], errors="coerce")).dt.days.clip(0, 9999).fillna(9999)
            elif out_col not in df.columns:
                df[out_col] = 9999

        # Ratio features
        df["collection_rate"]           = (df["total_collected"] / df["adj_placement_amount"].replace(0, np.nan)).fillna(0).clip(0, 1)
        df["balance_to_placement_ratio"]= (df["current_balance"]  / df["adj_placement_amount"].replace(0, np.nan)).fillna(1).clip(0, 2)
        df["ins_coverage_ratio"]        = (df["all_ins_bal"]       / df["total_charges"].replace(0, np.nan)).fillna(0).clip(0, 1)
        df["payment_frequency"]         = (df["n_payments"] / df["days_since_assign"].replace(0, np.nan)).fillna(0).clip(0, 1)

        # Binary flags
        df["has_secondary_insurance"] = df.get("secondary_inv", pd.Series(None, index=df.index)).notna().astype(int)
        df["has_general_enquiry"]     = df.get("general_enquire_request", pd.Series(None, index=df.index)).notna().astype(int)
        df["has_high_priority"]       = df.get("high_priority_request",   pd.Series(None, index=df.index)).notna().astype(int)
        for flag in ["ismydn", "ismypy", "ismynr"]:
            if flag in df.columns:
                df[flag] = df[flag].fillna(0).astype(int)
            else:
                df[flag] = 0

        # Ensure categorical columns exist
        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                df[col] = "UNKNOWN"
            df[col] = df[col].fillna("UNKNOWN").astype(str)

        return df

    def fit_transform(self, df: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Fit target encoders + scaler and return feature matrix."""
        df = df.copy()

        # Target encoding with 5-fold cross-fitting (no leakage)
        from sklearn.model_selection import KFold
        global_mean = y.mean()
        te_cols = np.zeros((len(df), len(CATEGORICAL_FEATURES)))

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        for fold_idx, (tr, va) in enumerate(kf.split(df)):
            for j, col in enumerate(CATEGORICAL_FEATURES):
                mapping = (y.iloc[tr].groupby(df[col].iloc[tr]).mean())
                te_cols[va, j] = df[col].iloc[va].map(mapping).fillna(global_mean).values

        # Fit encoders on full data
        for col in CATEGORICAL_FEATURES:
            self.target_encoders[col] = y.groupby(df[col]).mean().to_dict()

        # Build feature matrix
        num_mat  = df[NUMERIC_FEATURES].fillna(0).values.astype(float)
        bin_mat  = df[BINARY_FEATURES].fillna(0).values.astype(float)
        X = np.hstack([num_mat, te_cols, bin_mat])

        # Scale
        self.scaler.fit(X)
        self.fitted = True
        return self.scaler.transform(X)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data (accepts Celonis column names directly)."""
        assert self.fitted, "Pipeline not fitted. Call fit_transform() first."
        df = df.copy()

        te_cols = np.zeros((len(df), len(CATEGORICAL_FEATURES)))
        for j, col in enumerate(CATEGORICAL_FEATURES):
            global_mean = np.mean(list(self.target_encoders[col].values()))
            te_cols[:, j] = df[col].map(self.target_encoders[col]).fillna(global_mean).values

        num_mat = df[NUMERIC_FEATURES].fillna(0).values.astype(float)
        bin_mat = df[BINARY_FEATURES].fillna(0).values.astype(float)
        X = np.hstack([num_mat, te_cols, bin_mat])
        return self.scaler.transform(X)

    def save(self, path: str = None):
        path = path or os.path.join(ARTIFACT_DIR, "encoder_p2p_v2.pkl")
        joblib.dump(self, path)
        print(f"Pipeline saved → {path}")

    @classmethod
    def load(cls, path: str = None) -> "PropensityFeaturePipelineV2":
        path = path or os.path.join(ARTIFACT_DIR, "encoder_p2p_v2.pkl")
        return joblib.load(path)
