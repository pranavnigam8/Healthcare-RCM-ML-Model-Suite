"""
feature_engineering.py — Feature derivation and sklearn encoding pipeline.

The pipeline is serialized after fitting on train data and reloaded in score.py.
Target encoding is computed in-fold inside train.py to prevent leakage.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from category_encoders import TargetEncoder

from config import (
    ENCODER_PATH,
    INSURANCE_ORDINAL_MAP,
    AR_BUCKET_ORDINAL_MAP,
    BALANCE_SEGMENT_MAP,
    NUMERIC_FEATURES,
    BINARY_FEATURES,
    ORDINAL_FEATURES,
    TARGET_ENCODE_FEATURES,
    OHE_FEATURES,
    FREQ_ENCODE_FEATURES,
    REFERENCE_DATE,
)


# ─── Step 1: Derived Features (pure pandas, no fitting) ───────────────────────

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all engineered features. Call before the sklearn pipeline.
    No fitting required — all transformations are deterministic.
    """
    df = df.copy()
    ref = pd.Timestamp(REFERENCE_DATE)

    # Time-based
    df["service_date"] = pd.to_datetime(df["service_date"])
    df["days_since_service"] = (ref - df["service_date"]).dt.days.clip(0, 2000)

    # Balance and charge ratios
    df["self_pay_pct_of_charges"] = (
        df["self_pay_balance"] / df["total_charges"].replace(0, np.nan)
    ).fillna(0).clip(0, 1)

    df["balance_log"] = np.log1p(df["self_pay_balance"])

    df["monthly_plan_coverage_ratio"] = np.where(
        df["self_pay_balance"] > 0,
        df["payment_plan_monthly_amt"] / df["self_pay_balance"],
        0,
    ).clip(0, 1)

    df["statements_per_week"] = (
        df["statement_sent_count"]
        / (df["days_since_first_statement"] / 7).replace(0, np.nan)
    ).fillna(0).clip(0, 7)

    # Engagement composite
    df["is_contactable"] = (
        (df["guarantor_phone_on_file"] == 1) | (df["guarantor_email_on_file"] == 1)
    ).astype(int)

    df["has_phone_and_email"] = (
        (df["guarantor_phone_on_file"] == 1) & (df["guarantor_email_on_file"] == 1)
    ).astype(int)

    df["high_engagement_score"] = (
        df["portal_enrolled"]
        + df["payment_plan_active"]
        + df["is_contactable"]
    ).clip(0, 3)

    df["repeat_ed_user"] = (
        (df["visit_type"] == "ED") & (df["num_prior_visits_12mo"] >= 3)
    ).astype(int)

    # Interaction features
    df["balance_x_bad_debt"] = df["balance_log"] * df["bad_debt_flag_history"]

    df["employed_x_portal"] = (
        (df["employment_status"] == "Employed").astype(int) * df["portal_enrolled"]
    )

    df["plan_x_balance"] = df["payment_plan_active"] * df["balance_log"]

    # Payment history flags
    df["flag_no_pay_history"] = (df["has_payment_history"] == 0).astype(int)

    # Fill missing payment history fields
    df["pct_balances_paid_historical"] = df["pct_balances_paid_historical"].fillna(
        df["pct_balances_paid_historical"].median()
    )
    df["avg_days_to_pay_historical"] = df["avg_days_to_pay_historical"].fillna(999.0)
    df["median_payment_amount_historical"] = df[
        "median_payment_amount_historical"
    ].fillna(0.0)
    df["last_payment_days_ago"] = df["last_payment_days_ago"].fillna(9999)

    # Payment plan candidate flag (used in scoring output, not as model feature)
    # ── AR bucket (operational aging bucket) ─────────────────────────────────
    # Derived here so it's part of the serializable pipeline.
    df["ar_bucket"] = pd.cut(
        df["days_since_first_statement"],
        bins=[-1, 30, 60, 90, 120, 99999],
        labels=["0-30", "31-60", "61-90", "90-120", "120+"],
    ).astype(str)

    # ── Balance segment ────────────────────────────────────────────────────────
    # Small: automate / don't staff. Medium: payment plan sweet spot. Large: counsel.
    df["balance_segment"] = pd.cut(
        df["self_pay_balance"],
        bins=[0, 500, 3000, 999_999],
        labels=["Small", "Medium", "Large"],
    ).astype(str)

    # ── Cold start handling for new patients ──────────────────────────────────
    # New patients have no history. Fill with population mean, not median,
    # to avoid anchoring on existing payers who skew median upward.
    is_new = df["is_new_patient"].astype(bool)
    df.loc[is_new, "pct_balances_paid_historical"] = 0.18  # == population base rate
    df.loc[is_new, "avg_days_to_pay_historical"] = 999.0
    df.loc[is_new, "last_payment_days_ago"] = 9999

    # ── Operational flags (scoring output only, not model features) ───────────
    df["flag_payment_plan_candidate"] = (
        (~df["payment_plan_active"].astype(bool))
        & (df["self_pay_balance"].between(200, 2000))
        & (df["employment_status"] == "Employed")
    ).astype(int)

    df["flag_high_value_account"] = (df["self_pay_balance"] > 3000).astype(int)

    return df


# ─── Step 2: Ordinal Encoding (domain-ordered) ────────────────────────────────

def encode_ordinals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Insurance: domain-ordered propensity gradient
    df["insurance_type_primary"] = df["insurance_type_primary"].map(
        INSURANCE_ORDINAL_MAP
    ).fillna(2)

    # Financial class: A=3 (best), D=0 (worst)
    fc_map = {"A": 3, "B": 2, "C": 1, "D": 0}
    df["financial_class"] = df["financial_class"].map(fc_map).fillna(1)

    # AR bucket: propensity decreases as AR ages
    df["ar_bucket"] = df["ar_bucket"].map(AR_BUCKET_ORDINAL_MAP).fillna(2)

    # Balance segment: small balances more collectable
    df["balance_segment"] = df["balance_segment"].map(BALANCE_SEGMENT_MAP).fillna(1)

    return df


# ─── Step 3: Frequency Encoding (no fit needed) ───────────────────────────────

def add_frequency_encoding(df: pd.DataFrame, freq_maps: dict = None) -> tuple:
    """
    Returns transformed df and freq_maps dict (save for scoring reuse).
    If freq_maps is provided, use pre-computed maps (inference mode).
    """
    df = df.copy()
    computed_maps = {}

    for col in FREQ_ENCODE_FEATURES:
        if freq_maps is not None:
            fmap = freq_maps[col]
        else:
            fmap = df[col].value_counts().to_dict()
        df[f"{col}_freq"] = df[col].map(fmap).fillna(1)
        computed_maps[col] = fmap

    df = df.drop(columns=FREQ_ENCODE_FEATURES, errors="ignore")
    return df, computed_maps


# ─── Step 4: sklearn ColumnTransformer ────────────────────────────────────────

def build_column_transformer(
    target_encode_cols: list,
    ohe_cols: list,
    numeric_cols: list,
    binary_cols: list,
) -> ColumnTransformer:
    """
    Build the sklearn ColumnTransformer.
    Target encoding is applied OUTSIDE this transformer (in train.py)
    to allow fold-wise fitting. This transformer handles OHE + passthrough.
    """
    ohe_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "ohe",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary"),
        ),
    ])

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    ct = ColumnTransformer(
        transformers=[
            ("ohe", ohe_pipe, ohe_cols),
            ("num", numeric_pipe, numeric_cols),
            ("passthrough_binary", "passthrough", binary_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return ct


# ─── Main Pipeline Builder ────────────────────────────────────────────────────

class PropensityFeaturePipeline:
    """
    Wraps all feature engineering steps.
    fit() computes target encoding on training data.
    transform() applies everything including saved encoders.
    """

    def __init__(self, smoothing: int = 50):
        self.smoothing = smoothing
        self.target_encoder = TargetEncoder(
            cols=TARGET_ENCODE_FEATURES,
            smoothing=smoothing,
        )
        self.freq_maps = None
        self.ct = None
        self._is_fitted = False

    def fit_transform(self, df: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Use only on training data."""
        df = add_derived_features(df)
        df = encode_ordinals(df)
        df, self.freq_maps = add_frequency_encoding(df)

        # Target encoding — fit on train, transform train
        df[TARGET_ENCODE_FEATURES] = self.target_encoder.fit_transform(
            df[TARGET_ENCODE_FEATURES], y
        )

        # FREQ_ENCODE_FEATURES is empty (drg/icd10 dropped); no freq cols to append
        freq_encoded_cols = [f"{c}_freq" for c in FREQ_ENCODE_FEATURES]
        num_cols = NUMERIC_FEATURES + freq_encoded_cols

        self.ct = build_column_transformer(
            target_encode_cols=TARGET_ENCODE_FEATURES,
            ohe_cols=OHE_FEATURES,
            numeric_cols=num_cols,
            binary_cols=BINARY_FEATURES + ORDINAL_FEATURES + TARGET_ENCODE_FEATURES,
        )

        X = self.ct.fit_transform(df)
        self._is_fitted = True
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Use on validation / test / scoring data."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline not fitted. Call fit_transform first.")
        df = add_derived_features(df)
        df = encode_ordinals(df)
        df, _ = add_frequency_encoding(df, freq_maps=self.freq_maps)
        df[TARGET_ENCODE_FEATURES] = self.target_encoder.transform(
            df[TARGET_ENCODE_FEATURES]
        )
        return self.ct.transform(df)

    def get_feature_names(self) -> list:
        if self.ct is None:
            return []
        return list(self.ct.get_feature_names_out())

    def save(self, path: str = ENCODER_PATH):
        joblib.dump(self, path)
        print(f"Pipeline saved to {path}")

    @staticmethod
    def load(path: str = ENCODER_PATH) -> "PropensityFeaturePipeline":
        return joblib.load(path)
