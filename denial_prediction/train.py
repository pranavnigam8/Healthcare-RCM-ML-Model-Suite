"""
train.py — Two-model training pipeline for denial prediction.
  Model 1 (binary):   denied vs not denied (all claims)
  Model 2 (reason):   denial reason multiclass (denied claims only)

Both use HistGradientBoostingClassifier + Optuna tuning + isotonic calibration.
"""

import os
import pickle
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from config import (
    ARTIFACTS_DIR, DENIAL_REASON_COL, DENIAL_REASONS, ENCODER_BINARY_PATH,
    ENCODER_REASON_PATH, HGBT_PARAMS, MODEL_BINARY_PATH, MODEL_REASON_PATH,
    N_CV_FOLDS, OPTUNA_N_TRIALS, RANDOM_SEED, TARGET_COL,
)
from feature_engineering import DenialFeaturePipeline


# ── Calibrated wrapper (isotonic calibration, no cv='prefit') ─────────────────
class CalibratedWrapper:
    """
    HGBT + isotonic calibration via IsotonicRegression on OOF probabilities.
    cv='prefit' was removed in sklearn 1.4+ — this is the correct replacement.
    """
    def __init__(self, base_model: HistGradientBoostingClassifier, iso: IsotonicRegression):
        self.base_model = base_model
        self.iso        = iso

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        cal = self.iso.predict(raw)
        return np.column_stack([1 - cal, cal])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ── Optuna objective ──────────────────────────────────────────────────────────
def _make_objective(X: np.ndarray, y: np.ndarray, n_folds: int = 3):
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    def objective(trial):
        params = {
            **HGBT_PARAMS,
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 127),
            "learning_rate":  trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 10.0, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
        }
        scores = []
        for tr_idx, val_idx in cv.split(X, y):
            clf = HistGradientBoostingClassifier(**params)
            clf.fit(X[tr_idx], y[tr_idx])
            prob = clf.predict_proba(X[val_idx])[:, 1] if y.ndim == 1 else clf.predict_proba(X[val_idx])
            if y.ndim == 1:
                scores.append(roc_auc_score(y[val_idx], prob))
            else:
                # For multiclass use log_loss (lower = better → negate)
                scores.append(-log_loss(y[val_idx], prob))
        return np.mean(scores)

    return objective


# ── Module-level reason model wrapper (must be at module level for pickle) ─────
class FittedReasonModel:
    """Wraps the multiclass denial reason HGBT. Module-level so pickle works."""
    def __init__(self, clf, labels):
        self.clf    = clf
        self.labels = labels

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict_reasons(self, X: np.ndarray, top_k: int = 3) -> list:
        probs   = self.predict_proba(X)
        results = []
        for row in probs:
            top = sorted(zip(self.labels, row), key=lambda x: -x[1])[:top_k]
            results.append(top)
        return results


# ── Binary model training ─────────────────────────────────────────────────────
def train_binary(
    df: pd.DataFrame,
) -> tuple[CalibratedWrapper, DenialFeaturePipeline, dict]:
    """Train binary (denied / not denied) model."""
    print("\n  [Binary Model] Feature engineering...")
    pipeline = DenialFeaturePipeline()
    X = pipeline.fit_transform(df)
    y = df[TARGET_COL].values

    print(f"  [Binary Model] Feature matrix: {X.shape}  |  Denial rate: {y.mean()*100:.1f}%")

    # ── Optuna tuning ────────────────────────────────────────────────────────
    print(f"  [Binary Model] Optuna tuning ({OPTUNA_N_TRIALS} trials, 3-fold)...")
    t0    = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(_make_objective(X, y, n_folds=3), n_trials=OPTUNA_N_TRIALS, show_progress_bar=False)
    best_params = {**HGBT_PARAMS, **study.best_params}
    print(f"  [Binary Model] Best CV AUC: {study.best_value:.4f}  ({time.time()-t0:.0f}s)")

    # ── Full 5-fold CV for final AUC estimate ────────────────────────────────
    cv    = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof   = np.zeros(len(y))
    for tr, val in cv.split(X, y):
        clf = HistGradientBoostingClassifier(**best_params)
        clf.fit(X[tr], y[tr])
        oof[val] = clf.predict_proba(X[val])[:, 1]
    cv_auc = roc_auc_score(y, oof)
    print(f"  [Binary Model] OOF CV AUC: {cv_auc:.4f}")

    # ── Final model on full data + isotonic calibration on OOF probs ──────────
    base_clf = HistGradientBoostingClassifier(**best_params)
    base_clf.fit(X, y)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof, y)   # calibrate using OOF probabilities from CV above

    model   = CalibratedWrapper(base_clf, iso)
    metrics = {"cv_auc": cv_auc, "best_params": best_params, "n_train": len(y)}

    # Save
    pipeline.save(ENCODER_BINARY_PATH)
    with open(MODEL_BINARY_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"  [Binary Model] Saved → {MODEL_BINARY_PATH}")

    return model, pipeline, metrics


# ── Reason model training (multiclass on denied claims) ───────────────────────
def train_reason(df: pd.DataFrame) -> tuple:
    """
    Train 8-class denial reason classifier on DENIED claims only.
    Uses the same feature pipeline but fit independently to avoid leakage.
    """
    denied_df = df[df[TARGET_COL] == 1].copy().reset_index(drop=True)
    print(f"\n  [Reason Model] Training on {len(denied_df):,} denied claims...")

    # Encode reason as integer
    reason_to_int = {r: i for i, r in enumerate(DENIAL_REASONS)}
    int_to_reason = {i: r for r, i in reason_to_int.items()}
    y_reason      = denied_df[DENIAL_REASON_COL].map(reason_to_int).values

    # Feature pipeline (fit independently on denied subset)
    pipeline_r = DenialFeaturePipeline()
    # Temporarily set TARGET_COL to denied (all 1s here) for the target encoder
    # Since all are 1, target encoding won't help — use payer/specialty/cpt directly
    X_r = pipeline_r.fit_transform(denied_df.assign(**{TARGET_COL: 1}))

    # ── Multiclass HGBT ──────────────────────────────────────────────────────
    # No class_weight for multiclass (use balanced manually via sample_weight if needed)
    reason_params = {
        **HGBT_PARAMS,
        "class_weight": None,   # multiclass handles imbalance via loss
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
    }

    # Use KFold (not Stratified) — rare reason classes have too few samples for stratification
    from sklearn.model_selection import KFold
    cv      = KFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    oof_log = []
    for tr, val in cv.split(X_r, y_reason):
        # Only score on classes that appear in both splits
        tr_classes = np.unique(y_reason[tr])
        val_mask   = np.isin(y_reason[val], tr_classes)
        if val_mask.sum() == 0:
            continue
        clf = HistGradientBoostingClassifier(**reason_params)
        clf.fit(X_r[tr], y_reason[tr])
        prob = clf.predict_proba(X_r[val][val_mask])
        oof_log.append(-log_loss(
            y_reason[val][val_mask], prob,
            labels=list(range(len(DENIAL_REASONS)))
        ))

    print(f"  [Reason Model] CV log-loss: {np.mean(oof_log):.4f}" if oof_log else "  [Reason Model] CV skipped (small sample)")

    # Final fit
    clf_reason = HistGradientBoostingClassifier(**reason_params)
    clf_reason.fit(X_r, y_reason)
    model_r    = FittedReasonModel(clf_reason, DENIAL_REASONS)

    # Save
    pipeline_r.save(ENCODER_REASON_PATH)
    with open(MODEL_REASON_PATH, "wb") as f:
        pickle.dump(model_r, f)
    print(f"  [Reason Model] Saved → {MODEL_REASON_PATH}")

    return model_r, pipeline_r


# ── Main entry ────────────────────────────────────────────────────────────────
def train(df: pd.DataFrame) -> dict:
    print("\n── Training Binary Denial Model ─────────────────────────────")
    binary_model, binary_pipeline, binary_metrics = train_binary(df)

    print("\n── Training Reason Classifier ───────────────────────────────")
    reason_model, reason_pipeline = train_reason(df)

    return {
        "binary_model":    binary_model,
        "binary_pipeline": binary_pipeline,
        "binary_metrics":  binary_metrics,
        "reason_model":    reason_model,
        "reason_pipeline": reason_pipeline,
    }
