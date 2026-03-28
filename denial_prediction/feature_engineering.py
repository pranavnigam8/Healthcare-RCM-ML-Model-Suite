"""
feature_engineering.py — Denial Prediction feature pipeline.
Fits on training data, transforms train/test/scoring batches identically.
Handles target encoding with cross-fitting to prevent leakage.
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

from config import (
    ALL_FEATURES, ARTIFACTS_DIR, BINARY_FEATURES, ENCODER_BINARY_PATH,
    NUMERIC_FEATURES, OHE_FEATURES, ORDINAL_FEATURES, TARGET_COL,
    TARGET_ENCODE_FEATURES,
)


class DenialFeaturePipeline:
    """
    Fit-transform pipeline for denial prediction features.
    Produces a flat numpy array suitable for sklearn estimators.
    """

    def __init__(self):
        self.target_encode_maps: dict[str, dict] = {}
        self.target_encode_global: dict[str, float] = {}
        self.ohe: OneHotEncoder | None = None
        self.scaler: StandardScaler | None = None
        self.feature_names_: list[str] = []
        self._fitted = False

    # ── Target encoding helpers ────────────────────────────────────────────────
    def _fit_target_encode(self, df: pd.DataFrame, target: pd.Series, smoothing: float = 30.0):
        """Fit target mean encoding with smoothing (prevents overfit on rare categories)."""
        global_mean = target.mean()
        for col in TARGET_ENCODE_FEATURES:
            stats = (
                df.groupby(col)[target.name]
                .agg(["sum", "count"])
                .rename(columns={"sum": "s", "count": "n"})
            )
            # Smoothed target encoding: blend category mean toward global mean
            stats["encoded"] = (stats["s"] + smoothing * global_mean) / (stats["n"] + smoothing)
            self.target_encode_maps[col]   = stats["encoded"].to_dict()
            self.target_encode_global[col] = global_mean

    def _apply_target_encode(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in TARGET_ENCODE_FEATURES:
            enc_col = f"{col}_te"
            out[enc_col] = (
                out[col]
                .map(self.target_encode_maps[col])
                .fillna(self.target_encode_global[col])
            )
        return out

    # ── Cross-fitted target encoding (prevents label leakage in training) ──────
    def _cross_fit_target_encode(
        self, df: pd.DataFrame, target: pd.Series, n_folds: int = 5
    ) -> pd.DataFrame:
        """
        For the training set: encode each sample using the mean computed on the
        OTHER folds. Avoids the leakage that naive target encoding causes.
        """
        out = df.copy()
        idx = np.arange(len(df))
        np.random.default_rng(42).shuffle(idx)
        folds = np.array_split(idx, n_folds)
        global_mean = target.mean()

        for col in TARGET_ENCODE_FEATURES:
            enc_col   = f"{col}_te"
            encoded   = np.full(len(df), global_mean)
            for fi, fold_idx in enumerate(folds):
                train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
                stats = (
                    df.iloc[train_idx].groupby(col)[target.iloc[train_idx].name]
                    .agg(["sum", "count"])
                    .rename(columns={"sum": "s", "count": "n"})
                )
                smoothing = 30.0
                stats["enc"] = (stats["s"] + smoothing * global_mean) / (stats["n"] + smoothing)
                enc_map = stats["enc"].to_dict()
                fold_vals = df.iloc[fold_idx][col].map(enc_map).fillna(global_mean).values
                encoded[fold_idx] = fold_vals
            out[enc_col] = encoded

        return out

    # ── Main fit_transform ────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        target = df[TARGET_COL]

        # 1. Target encoding (cross-fitted on train set)
        self._fit_target_encode(
            df.assign(**{TARGET_COL: target}), target.rename(TARGET_COL)
        )
        df_enc = self._cross_fit_target_encode(
            df.assign(**{TARGET_COL: target}), target.rename(TARGET_COL)
        )

        # 2. OHE
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ohe_arr  = self.ohe.fit_transform(df_enc[OHE_FEATURES])
        ohe_names = [f"{col}_{cat}" for col, cats in zip(OHE_FEATURES, self.ohe.categories_)
                     for cat in cats]

        # 3. Assemble numeric block
        te_cols    = [f"{c}_te" for c in TARGET_ENCODE_FEATURES]
        num_block  = df_enc[NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES + te_cols].values.astype(float)
        X          = np.hstack([num_block, ohe_arr])

        # 4. Scale
        self.scaler      = StandardScaler()
        X_scaled         = self.scaler.fit_transform(X)
        self.feature_names_ = (
            NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES + te_cols + ohe_names
        )
        self._fitted = True
        return X_scaled

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self._fitted, "Call fit_transform first."
        df_enc  = self._apply_target_encode(df)
        ohe_arr = self.ohe.transform(df_enc[OHE_FEATURES])
        te_cols = [f"{c}_te" for c in TARGET_ENCODE_FEATURES]
        num_block = df_enc[NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES + te_cols].values.astype(float)
        X = np.hstack([num_block, ohe_arr])
        return self.scaler.transform(X)

    def save(self, path: str = ENCODER_BINARY_PATH):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"  Encoder saved → {path}")

    @staticmethod
    def load(path: str = ENCODER_BINARY_PATH) -> "DenialFeaturePipeline":
        with open(path, "rb") as f:
            return pickle.load(f)
