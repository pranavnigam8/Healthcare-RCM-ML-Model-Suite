"""
DP v2 Training
Binary denial model + 8-class reason model
HistGradientBoostingClassifier + Optuna + Isotonic calibration
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from config import (
    HGBT_PARAMS, N_SPLITS, N_OPTUNA_TRIALS, RANDOM_STATE,
    TEST_SIZE, TARGET_BINARY, TARGET_REASON, ALL_FEATURES,
    DENIAL_REASONS, ARTIFACT_DIR,
)
from feature_engineering import DenialFeaturePipelineV2

os.makedirs(ARTIFACT_DIR, exist_ok=True)


# Module-level for pickle compatibility
class CalibratedWrapper:
    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator

    def predict_proba(self, X):
        raw = self.base_model.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        return np.column_stack([1 - cal, cal])


class FittedReasonModel:
    def __init__(self, clf, label_encoder):
        self.clf           = clf
        self.label_encoder = label_encoder

    def predict_reasons(self, X, top_k: int = 3):
        probs  = self.clf.predict_proba(X)
        labels = self.label_encoder.classes_
        return [
            sorted(zip(labels, row), key=lambda x: -x[1])[:top_k]
            for row in probs
        ]


def _optuna_tune(X_tr, y_tr):
    def objective(trial):
        params = {
            "max_iter":          trial.suggest_int("max_iter", 200, 600),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 10, 50),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 5.0),
            "max_leaf_nodes":    trial.suggest_int("max_leaf_nodes", 20, 60),
            "random_state":      RANDOM_STATE,
        }
        kf   = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        aucs = []
        for tr_i, va_i in kf.split(X_tr):
            clf = HistGradientBoostingClassifier(**params)
            clf.fit(X_tr[tr_i], y_tr[tr_i])
            aucs.append(roc_auc_score(y_tr[va_i], clf.predict_proba(X_tr[va_i])[:, 1]))
        return np.mean(aucs)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best = {**study.best_params, "random_state": RANDOM_STATE}
    print(f"  Best Optuna AUC: {study.best_value:.4f}")
    return best


def train_binary(df_tr, y_tr, X_tr):
    """Train binary denial classifier with OOF calibration."""
    best_params = _optuna_tune(X_tr, y_tr)

    kf        = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(X_tr))
    for tr_i, va_i in kf.split(X_tr):
        clf = HistGradientBoostingClassifier(**best_params)
        clf.fit(X_tr[tr_i], y_tr[tr_i])
        oof_probs[va_i] = clf.predict_proba(X_tr[va_i])[:, 1]

    iso      = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_probs, y_tr)

    base_clf = HistGradientBoostingClassifier(**best_params)
    base_clf.fit(X_tr, y_tr)
    return CalibratedWrapper(base_clf, iso)


def train_reason(df_tr, X_tr):
    """Train 8-class denial reason classifier (on denied claims only)."""
    denied_mask = df_tr[TARGET_REASON].isin(DENIAL_REASONS)
    df_denied   = df_tr[denied_mask].reset_index(drop=True)
    X_denied    = X_tr[denied_mask.values]

    le = LabelEncoder()
    y_reason = le.fit_transform(df_denied[TARGET_REASON])

    # KFold (not Stratified) to handle rare reason classes safely
    best_params = {**HGBT_PARAMS}
    clf = HistGradientBoostingClassifier(**best_params)
    clf.fit(X_denied, y_reason)

    return FittedReasonModel(clf, le)


def train(df: pd.DataFrame):
    """Train both models. Returns (binary_model, reason_model, pipeline, test_df)."""
    y = df[TARGET_BINARY].values

    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )
    df_tr, df_te = df.iloc[idx_tr].reset_index(drop=True), df.iloc[idx_te].reset_index(drop=True)
    y_tr, y_te   = y[idx_tr], y[idx_te]

    # Feature pipeline — normalize first, then encode
    pipeline    = DenialFeaturePipelineV2()
    df_tr_norm  = pipeline.normalize_columns(df_tr)
    df_te_norm  = pipeline.normalize_columns(df_te)

    # Re-attach target columns after normalization
    df_tr_norm[TARGET_BINARY] = y_tr
    df_tr_norm[TARGET_REASON] = df_tr[TARGET_REASON].values
    df_te_norm[TARGET_BINARY] = y_te
    df_te_norm[TARGET_REASON] = df_te[TARGET_REASON].values

    X_tr = pipeline.fit_transform(df_tr_norm, pd.Series(y_tr))
    X_te = pipeline.transform(df_te_norm)

    # Binary model
    print("  Training binary denial model...")
    model_binary = train_binary(df_tr_norm, y_tr, X_tr)

    # Reason model
    print("  Training reason classifier...")
    model_reason = train_reason(df_tr_norm, X_tr)

    # Test evaluation
    test_probs = model_binary.predict_proba(X_te)[:, 1]
    test_auc   = roc_auc_score(y_te, test_probs)
    print(f"  Test ROC-AUC (binary): {test_auc:.4f}")

    # Save train score distribution
    train_scores = model_binary.predict_proba(X_tr)[:, 1]
    np.save(os.path.join(ARTIFACT_DIR, "train_score_distribution.npy"), train_scores)

    # Save test set
    df_te_out                   = df_te_norm.copy()
    df_te_out["predicted_prob"] = test_probs
    df_te_out["actual"]         = y_te
    df_te_out.to_csv(os.path.join(ARTIFACT_DIR, "test_set_with_preds.csv"), index=False)

    # Save artifacts
    with open(os.path.join(ARTIFACT_DIR, "model_denial_binary_v2.pkl"), "wb") as f:
        pickle.dump(model_binary, f)
    with open(os.path.join(ARTIFACT_DIR, "model_denial_reason_v2.pkl"), "wb") as f:
        pickle.dump(model_reason, f)
    pipeline.save()
    print(f"  Artifacts saved → {ARTIFACT_DIR}")

    return model_binary, model_reason, pipeline, df_te_out


if __name__ == "__main__":
    from data_generator import generate_training_dataset
    print("Generating training data...")
    df = generate_training_dataset(50_000)
    print(f"  {len(df):,} claims | denial rate: {df['denied_flag'].mean():.1%}")
    print("Training DP v2...")
    train(df)
