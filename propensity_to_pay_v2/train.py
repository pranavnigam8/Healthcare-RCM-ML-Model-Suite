"""
P2P v2 Training
HistGradientBoostingClassifier + Optuna tuning + Isotonic calibration
"""

import os, joblib, json, warnings
import numpy as np
import pandas as pd
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from config import (
    HGBT_PARAMS, N_SPLITS, N_OPTUNA_TRIALS, RANDOM_STATE,
    TEST_SIZE, TARGET, ALL_FEATURES, ARTIFACT_DIR,
)
from feature_engineering import PropensityFeaturePipelineV2

os.makedirs(ARTIFACT_DIR, exist_ok=True)


# Must be module-level for joblib serialization
class CalibratedWrapper:
    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator

    def predict_proba(self, X):
        raw = self.base_model.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        return np.column_stack([1 - cal, cal])


def train(df: pd.DataFrame):
    """Train P2P v2 model. Returns (model, pipeline, test_df)."""
    y = df[TARGET].values

    # Train/test split
    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )
    df_tr, df_te = df.iloc[idx_tr].reset_index(drop=True), df.iloc[idx_te].reset_index(drop=True)
    y_tr, y_te   = y[idx_tr], y[idx_te]

    # Feature pipeline
    pipeline = PropensityFeaturePipelineV2()
    X_tr = pipeline.fit_transform(df_tr, pd.Series(y_tr))
    X_te = pipeline.transform(df_te)

    # ── Optuna hyperparameter tuning ─────────────────────────────────────────
    def objective(trial):
        params = {
            "max_iter":          trial.suggest_int("max_iter", 200, 600),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 10, 60),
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
    best_params = {**study.best_params, "random_state": RANDOM_STATE}
    print(f"  Best Optuna AUC: {study.best_value:.4f} | params: {best_params}")

    # ── OOF calibration ──────────────────────────────────────────────────────
    kf        = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(X_tr))

    for tr_i, va_i in kf.split(X_tr):
        clf = HistGradientBoostingClassifier(**best_params)
        clf.fit(X_tr[tr_i], y_tr[tr_i])
        oof_probs[va_i] = clf.predict_proba(X_tr[va_i])[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_probs, y_tr)

    # Final model on full training set
    base_clf = HistGradientBoostingClassifier(**best_params)
    base_clf.fit(X_tr, y_tr)
    model = CalibratedWrapper(base_clf, iso)

    # Save train score distribution for PSI
    train_scores = model.predict_proba(X_tr)[:, 1]
    np.save(os.path.join(ARTIFACT_DIR, "train_score_distribution.npy"), train_scores)

    # Save test set with predictions
    test_probs = model.predict_proba(X_te)[:, 1]
    test_auc   = roc_auc_score(y_te, test_probs)
    print(f"  Test ROC-AUC: {test_auc:.4f}")

    df_te_out = df_te.copy()
    df_te_out["predicted_prob"] = test_probs
    df_te_out["actual"]         = y_te
    df_te_out.to_csv(os.path.join(ARTIFACT_DIR, "test_set_with_preds.csv"), index=False)

    # Save artifacts
    joblib.dump(model,    os.path.join(ARTIFACT_DIR, "model_p2p_v2.pkl"))
    pipeline.save()
    print(f"  Artifacts saved → {ARTIFACT_DIR}")

    return model, pipeline, df_te_out


if __name__ == "__main__":
    from data_generator import generate_training_dataset
    print("Generating training data...")
    df = generate_training_dataset(50_000)
    print(f"  {len(df):,} accounts | paid rate: {df['paid_flag'].mean():.1%}")
    print("Training P2P v2...")
    train(df)
