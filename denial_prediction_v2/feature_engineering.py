"""
DP v2 Feature Engineering
Accepts DataFrames with exact Celonis 835 Remittance column names.
MLWB-compatible: call transform(df) with raw Celonis export.
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from datetime import date

warnings.filterwarnings("ignore")

from config import (
    REMIT_RENAME, AR_JOIN_RENAME,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES, ALL_FEATURES,
    ARTIFACT_DIR,
)


class DenialFeaturePipelineV2:
    """
    Two-step pipeline:
      1. normalize_columns() – rename Celonis → snake_case, compute derived cols
      2. fit_transform() / transform() – target encode + scale
    """

    def __init__(self):
        self.target_encoders: dict  = {}
        self.scaler: StandardScaler = StandardScaler()
        self.fitted: bool           = False
        self.feature_names: list    = ALL_FEATURES

    # ── Public interface ─────────────────────────────────────────────────────
    def normalize_columns(self, df: pd.DataFrame,
                          ar_master_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Rename Celonis 835 column names to snake_case and compute derived features.
        ar_master_df (optional) joins Financial Class & Insurance Level from AR Master.
        """
        df = df.copy()

        # Rename 835 Remittance columns
        df = df.rename(columns={k: v for k, v in REMIT_RENAME.items() if k in df.columns})

        # Join AR Master fields if provided
        if ar_master_df is not None:
            ar = ar_master_df.copy()
            ar = ar.rename(columns={k: v for k, v in AR_JOIN_RENAME.items() if k in ar.columns})
            # Join on pat_acct_num ↔ account_key
            join_key = "pat_acct_num" if "pat_acct_num" in df.columns else "PatAcctNum"
            if "account_key" in ar.columns:
                ar = ar.rename(columns={"account_key": join_key})
            df = df.merge(
                ar[[join_key, "financial_class", "insurance_level_1"]].drop_duplicates(join_key),
                on=join_key, how="left"
            )

        # Ensure AR fields exist
        for col, default in [("financial_class", "Unknown"), ("insurance_level_1", "Unknown")]:
            if col not in df.columns:
                df[col] = default
            df[col] = df[col].fillna("Unknown")

        # Derived numeric features
        admit  = pd.to_datetime(df.get("admit_date"), errors="coerce")
        disch  = pd.to_datetime(df.get("discharge_date"), errors="coerce")
        resp   = pd.to_datetime(df.get("date_of_payor_response"), errors="coerce")

        df["los"]              = (disch - admit).dt.days.clip(0, 60).fillna(0)
        df["days_to_response"] = (resp  - admit).dt.days.clip(0, 180).fillna(60)
        df["charge_approval_ratio"]   = (df["total_approved_amount"] / df["total_charge"].replace(0, np.nan)).fillna(0).clip(0, 1)
        df["patient_liability_ratio"] = (df["patient_responsibility"] / df["total_charge"].replace(0, np.nan)).fillna(0).clip(0, 1)
        df["billing_sequence_num"]    = pd.to_numeric(df.get("billing_sequence", 1), errors="coerce").fillna(1)

        # Binary flags
        df["is_medicare"]               = (df["payor_name"].str.lower().str.contains("medicare", na=False)).astype(int)
        df["is_inpatient"]              = df["bill_type"].astype(str).str.startswith("1").fillna(False).astype(int)
        df["is_secondary_billing"]      = (df["billing_sequence_num"] > 1).astype(int)
        df["has_patient_responsibility"]= (df.get("patient_responsibility", pd.Series(0, index=df.index)) > 0).astype(int)

        # Numeric fill
        for col in NUMERIC_FEATURES:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # Categorical fill
        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                df[col] = "UNKNOWN"
            df[col] = df[col].fillna("UNKNOWN").astype(str)

        return df

    def fit_transform(self, df: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Fit target encoders + scaler. Returns feature matrix."""
        from sklearn.model_selection import KFold
        df = df.copy()

        global_mean = y.mean()
        te_cols = np.zeros((len(df), len(CATEGORICAL_FEATURES)))
        kf = KFold(n_splits=5, shuffle=True, random_state=42)

        for _, (tr, va) in enumerate(kf.split(df)):
            for j, col in enumerate(CATEGORICAL_FEATURES):
                mapping = y.iloc[tr].groupby(df[col].iloc[tr]).mean()
                te_cols[va, j] = df[col].iloc[va].map(mapping).fillna(global_mean).values

        for col in CATEGORICAL_FEATURES:
            self.target_encoders[col] = y.groupby(df[col]).mean().to_dict()

        num_mat = df[NUMERIC_FEATURES].fillna(0).values.astype(float)
        bin_mat = df[BINARY_FEATURES].fillna(0).values.astype(float)
        X = np.hstack([num_mat, te_cols, bin_mat])
        self.scaler.fit(X)
        self.fitted = True
        return self.scaler.transform(X)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data (accepts Celonis column names directly)."""
        assert self.fitted, "Pipeline not fitted."
        te_cols = np.zeros((len(df), len(CATEGORICAL_FEATURES)))
        for j, col in enumerate(CATEGORICAL_FEATURES):
            gm = np.mean(list(self.target_encoders[col].values()))
            te_cols[:, j] = df[col].map(self.target_encoders[col]).fillna(gm).values
        num_mat = df[NUMERIC_FEATURES].fillna(0).values.astype(float)
        bin_mat = df[BINARY_FEATURES].fillna(0).values.astype(float)
        return self.scaler.transform(np.hstack([num_mat, te_cols, bin_mat]))

    def save(self, path: str = None):
        path = path or os.path.join(ARTIFACT_DIR, "encoder_denial_v2.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Pipeline saved → {path}")

    @classmethod
    def load(cls, path: str = None) -> "DenialFeaturePipelineV2":
        path = path or os.path.join(ARTIFACT_DIR, "encoder_denial_v2.pkl")
        with open(path, "rb") as f:
            return pickle.load(f)
