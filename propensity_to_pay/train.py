"""
train.py — Model training with time-based split, stratified CV, and Optuna tuning.

Uses sklearn HistGradientBoostingClassifier — same histogram-based algorithm as
LightGBM/XGBoost with no libomp system dependency on macOS.

Flow:
  1. Exclude payment plan + NSA dispute accounts
  2. Time-based OOT split (most recent 20% = test)
  3. Stratified 5-fold CV → base AUC
  4. Optuna hyperparameter search (20 trials, 3-fold)
  5. Retrain final model with isotonic calibration
  6. Save model + pipeline
"""

import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from config import (
    TARGET_COL, MODEL_PATH, ARTIFACTS_DIR,
    HGBT_BASE_PARAMS, OPTUNA_N_TRIALS, N_CV_FOLDS, RANDOM_SEED,
)
from feature_engineering import PropensityFeaturePipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


class CalibratedWrapper:
    """
    Post-hoc isotonic calibration without sklearn's CalibratedClassifierCV.
    cv='prefit' was removed in sklearn 1.4+; this is the lightweight replacement.
    """
    def __init__(self, base_model: HistGradientBoostingClassifier, iso_reg: IsotonicRegression):
        self.base_model = base_model
        self.iso_reg = iso_reg

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        calibrated = self.iso_reg.predict(raw)
        return np.column_stack([1 - calibrated, calibrated])


# ─── Data Splitting ───────────────────────────────────────────────────────────

def time_based_split(df: pd.DataFrame, test_frac: float = 0.20):
    """Split by service_date: oldest = train, most recent = OOT test."""
    df = df.sort_values("service_date").reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_frac))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    print(
        f"Train: {len(train):,} | OOT Test: {len(test):,} | "
        f"Train ends: {train['service_date'].max().date()} | "
        f"Test starts: {test['service_date'].min().date()}"
    )
    return train, test


# ─── Cross-Validation ─────────────────────────────────────────────────────────

def run_cv(X: np.ndarray, y: np.ndarray, params: dict, n_splits: int = N_CV_FOLDS) -> tuple:
    """
    Stratified K-Fold CV.
    HistGBT handles its own early stopping internally via validation_fraction.
    Returns OOF predictions and mean n_iter across folds.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    oof_preds = np.zeros(len(y))
    best_iters = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        model = HistGradientBoostingClassifier(**params)
        model.fit(X[train_idx], y[train_idx])
        oof_preds[val_idx] = model.predict_proba(X[val_idx])[:, 1]
        best_iters.append(model.n_iter_)

    oof_auc = roc_auc_score(y, oof_preds)
    mean_best_iter = int(np.mean(best_iters))
    return oof_preds, oof_auc, mean_best_iter


# ─── Optuna Hyperparameter Search ────────────────────────────────────────────

def build_optuna_objective(X: np.ndarray, y: np.ndarray):
    def objective(trial):
        params = {
            **HGBT_BASE_PARAMS,
            "max_leaf_nodes": trial.suggest_categorical("max_leaf_nodes", [31, 63, 127, 255]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
            "max_iter": 300,  # fixed for speed during search
        }
        _, auc, _ = run_cv(X, y, params, n_splits=3)
        return auc
    return objective


def tune_hyperparameters(X: np.ndarray, y: np.ndarray, n_trials: int = OPTUNA_N_TRIALS) -> dict:
    print(f"Running Optuna ({n_trials} trials, 3-fold CV each)...")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
    )
    study.optimize(build_optuna_objective(X, y), n_trials=n_trials, show_progress_bar=True)
    best_params = {**HGBT_BASE_PARAMS, **study.best_params}
    print(f"Best CV AUC: {study.best_value:.4f} | Params: {study.best_params}")
    return best_params


# ─── Final Model Training ─────────────────────────────────────────────────────

def train_final_model(X_train, y_train, params, n_estimators):
    params_final = {**params, "max_iter": n_estimators}
    base_model = HistGradientBoostingClassifier(**params_final)

    # Reserve 15% of train for isotonic calibration
    cal_split = int(len(X_train) * 0.15)
    X_cal, y_cal = X_train[:cal_split], y_train[:cal_split]
    X_fit, y_fit = X_train[cal_split:], y_train[cal_split:]

    base_model.fit(X_fit, y_fit)
    print(f"  Converged at iteration: {base_model.n_iter_}")

    # Isotonic calibration on held-out calibration set
    raw_cal = base_model.predict_proba(X_cal)[:, 1]
    iso_reg = IsotonicRegression(out_of_bounds="clip")
    iso_reg.fit(raw_cal, y_cal)

    return CalibratedWrapper(base_model, iso_reg), base_model


# ─── Main ─────────────────────────────────────────────────────────────────────

def train(df: pd.DataFrame, tune: bool = True, n_optuna_trials: int = OPTUNA_N_TRIALS):
    df = df.drop(columns=["_true_propensity"], errors="ignore")

    # ── Exclusions before training ────────────────────────────────────────────
    n_plan = df["payment_plan_active"].sum()
    df = df[df["payment_plan_active"] == 0].copy()
    print(f"  Excluded {n_plan:,} payment plan accounts (label leakage prevention)")

    n_dispute = df["nsa_dispute_flag"].sum()
    df = df[df["nsa_dispute_flag"] == 0].copy()
    print(f"  Excluded {n_dispute:,} NSA dispute accounts")

    print(f"  Training set: {len(df):,} accounts | base rate: {df[TARGET_COL].mean():.1%}")

    train_df, test_df = time_based_split(df)

    y_train = train_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values
    X_train_raw = train_df.drop(columns=[TARGET_COL])
    X_test_raw = test_df.drop(columns=[TARGET_COL])

    print("Fitting feature engineering pipeline...")
    pipeline = PropensityFeaturePipeline()
    X_train = pipeline.fit_transform(X_train_raw, pd.Series(y_train))
    X_test = pipeline.transform(X_test_raw)
    print(f"Feature matrix: {X_train.shape[1]} features")

    print("Running 5-fold CV with base params...")
    oof_preds, base_auc, mean_best_iter = run_cv(X_train, y_train, HGBT_BASE_PARAMS)
    print(f"Base CV AUC: {base_auc:.4f} | Mean iterations: {mean_best_iter}")

    if tune:
        best_params = tune_hyperparameters(X_train, y_train, n_optuna_trials)
        _, tuned_auc, mean_best_iter = run_cv(X_train, y_train, best_params)
        print(f"Tuned CV AUC: {tuned_auc:.4f}")
    else:
        best_params = HGBT_BASE_PARAMS

    print(f"Training final model...")
    calibrated_model, base_model = train_final_model(
        X_train, y_train, best_params, mean_best_iter
    )

    test_preds = calibrated_model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_preds)
    print(f"OOT Test AUC: {test_auc:.4f}")

    joblib.dump(calibrated_model, MODEL_PATH)
    pipeline.save()
    print(f"Model saved: {MODEL_PATH}")

    test_df["predicted_proba"] = test_preds
    test_df.to_csv(f"{ARTIFACTS_DIR}/test_set_with_preds.csv", index=False)

    return calibrated_model, base_model, pipeline, test_df


if __name__ == "__main__":
    from data_generator import generate_all
    df = generate_all()
    train(df, tune=True, n_optuna_trials=OPTUNA_N_TRIALS)
