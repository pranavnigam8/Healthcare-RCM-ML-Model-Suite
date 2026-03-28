"""P2P v2 — End-to-End Pipeline Orchestrator"""

import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))

from config import DATA_DIR, ARTIFACT_DIR, REPORT_DIR

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(os.path.join(REPORT_DIR, "plots"), exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, "scored"), exist_ok=True)


def main():
    t0 = time.time()
    print("=" * 60)
    print("  Propensity to Pay  v2")
    print("  Celonis Column-Aligned | MLWB-Ready")
    print("=" * 60)

    # 1. Generate training data
    print("\n[1/4] Generating synthetic training data...")
    from data_generator import generate_training_dataset, generate_ar_master, generate_transactional
    import numpy as np
    df = generate_training_dataset(50_000)
    df.to_csv(os.path.join(DATA_DIR, "synthetic_training_data.csv"), index=False)
    print(f"      {len(df):,} accounts | paid rate: {df['paid_flag'].mean():.1%}")

    # 2. Train
    print("\n[2/4] Training model (Optuna 20 trials + 5-fold calibration)...")
    from train import train
    model, pipeline, test_df = train(df)

    # 3. Evaluate
    print("\n[3/4] Evaluating...")
    from evaluate import evaluate
    report = evaluate(model, pipeline, test_df)

    # 4. Score a fresh batch
    print("\n[4/4] Scoring fresh batch (5,000 accounts)...")
    rng   = np.random.default_rng(77)
    ar_df = generate_ar_master(5_000, rng)
    tr_df = generate_transactional(ar_df, rng)
    from score import run_batch_score
    scored = run_batch_score(ar_df, tr_df)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  P2P v2 COMPLETE  ({elapsed:.0f}s)")
    print(f"  ROC-AUC : {report['roc_auc']:.4f}  |  Gini: {report['gini']:.4f}")
    print(f"  KS      : {report['ks_stat']:.4f}  |  Top-decile lift: {report['top_decile_lift']}x")
    print(f"  Scored  : {len(scored):,} accounts")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
