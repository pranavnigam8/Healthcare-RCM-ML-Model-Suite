"""
main.py — E2E orchestrator. Runs the full pipeline from data generation to scoring.

Usage:
  python main.py                          # Full E2E with Optuna tuning
  python main.py --no-tune               # Skip Optuna (faster, uses base params)
  python main.py --score-only            # Score from saved model (skip training)
  python main.py --n-patients 10000      # Smaller dataset for quick testing
"""

import argparse
import os
import time

import pandas as pd

from config import ARTIFACTS_DIR, DATA_DIR, REPORTS_DIR


def run_pipeline(tune: bool = True, n_patients: int = 50_000, score_only: bool = False):
    start = time.time()
    print("=" * 60)
    print("  Propensity to Pay — E2E Pipeline")
    print("=" * 60)

    if not score_only:
        # ── Step 1: Generate synthetic data ──────────────────────────
        print("\n[1/4] Generating synthetic training data...")
        from data_generator import generate_all
        df = generate_all(n=n_patients)
        raw_path = os.path.join(DATA_DIR, "synthetic_training_data.csv")
        df.to_csv(raw_path, index=False)
        print(f"  Saved raw data: {raw_path}")

        # ── Step 2: Train model ───────────────────────────────────────
        print("\n[2/4] Training model...")
        from train import train
        calibrated_model, base_model, pipeline, test_df = train(
            df, tune=tune
        )

        # Save training score distribution for PSI monitoring
        import numpy as np
        import joblib
        X_train_raw = pd.read_csv(raw_path, parse_dates=["service_date"])
        # We'll use the test predictions as a proxy — in production, save OOF scores
        np.save(
            os.path.join(ARTIFACTS_DIR, "train_score_distribution.npy"),
            test_df["predicted_proba"].values,
        )

    else:
        # Load from saved artifacts
        print("\n[1/4] Loading saved model artifacts...")
        import joblib
        from feature_engineering import PropensityFeaturePipeline

        calibrated_model = joblib.load(os.path.join(ARTIFACTS_DIR, "model_lgbm_v1.pkl"))
        base_model = (
            calibrated_model.estimator
            if hasattr(calibrated_model, "estimator")
            else calibrated_model
        )
        pipeline = PropensityFeaturePipeline.load()
        test_df = pd.read_csv(
            os.path.join(ARTIFACTS_DIR, "test_set_with_preds.csv"),
            parse_dates=["service_date"],
        )
        print("  Artifacts loaded.")

    # ── Step 3: Evaluate ─────────────────────────────────────────────
    print("\n[3/4] Evaluating model on out-of-time test set...")
    from evaluate import evaluate
    report, lift_table = evaluate(test_df, base_model, pipeline)

    # ── Step 4: Score (simulate new accounts batch) ───────────────────
    print("\n[4/4] Scoring new accounts (using test set as demo)...")
    from score import score

    # In production: load actual new accounts CSV
    # Here we re-score the test set without the target column as a demo
    new_accounts = test_df.drop(
        columns=["paid_within_90_days", "predicted_proba", "_true_propensity"],
        errors="ignore",
    ).head(1000)

    scored_df, monitoring = score(
        new_accounts,
        output_dir=os.path.join(DATA_DIR, "scored"),
        compute_reasons=True,
    )

    # ── Summary ──────────────────────────────────────────────────────
    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print("  Pipeline Complete")
    print("=" * 60)
    print(f"  Time elapsed:     {elapsed:.0f}s")
    print(f"  ROC-AUC:          {report['roc_auc']:.4f}")
    print(f"  KS Statistic:     {report['ks_statistic']:.4f}")
    print(f"  Decile 1 Lift:    {report['decile_1_lift']:.2f}x")
    print(f"  Health:           {report['health_flags'][0]}")
    print(f"\n  Outputs:")
    print(f"    Model:          {ARTIFACTS_DIR}/model_lgbm_v1.pkl")
    print(f"    Evaluation:     {REPORTS_DIR}/evaluation_report.json")
    print(f"    Lift table:     {REPORTS_DIR}/decile_lift_table.csv")
    print(f"    Scored batch:   {DATA_DIR}/scored/")
    print(f"    Plots:          {REPORTS_DIR}/plots/")

    return report, scored_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Propensity to Pay E2E Pipeline")
    parser.add_argument("--no-tune", action="store_true",
                        help="Skip Optuna hyperparameter tuning")
    parser.add_argument("--score-only", action="store_true",
                        help="Skip training, load saved model")
    parser.add_argument("--n-patients", type=int, default=50_000,
                        help="Number of synthetic patients to generate")
    args = parser.parse_args()

    run_pipeline(
        tune=not args.no_tune,
        n_patients=args.n_patients,
        score_only=args.score_only,
    )
