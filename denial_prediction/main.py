"""
main.py — Denial Prediction E2E orchestrator.
Usage:
  python main.py               # full pipeline: generate → train → evaluate → score
  python main.py --score-only  # load saved model, score fresh batch
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from config import (
    ARTIFACTS_DIR, DATA_DIR, N_CLAIMS, RANDOM_SEED, REFERENCE_DATE,
)

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║        Denial Prediction — Pre-Submission RCM Model          ║
║        Two-stage: Binary denial + Reason classifier          ║
╚══════════════════════════════════════════════════════════════╝
"""


def run_pipeline(score_only: bool = False):
    print(BANNER)
    t_start = time.time()

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    print("[1/4] Generating synthetic claims data...")
    from data_generator import generate_claims
    df = generate_claims(n=N_CLAIMS, seed=RANDOM_SEED)

    # ── Step 2: Train / load ──────────────────────────────────────────────────
    from config import MODEL_BINARY_PATH, MODEL_REASON_PATH

    if score_only:
        print("\n[2/4] Score-only mode — loading saved models...")
        import pickle
        from feature_engineering import DenialFeaturePipeline
        from config import ENCODER_BINARY_PATH, ENCODER_REASON_PATH
        with open(MODEL_BINARY_PATH,  "rb") as f: binary_model   = pickle.load(f)
        with open(MODEL_REASON_PATH,  "rb") as f: reason_model   = pickle.load(f)
        binary_pipeline = DenialFeaturePipeline.load(ENCODER_BINARY_PATH)
        reason_pipeline = DenialFeaturePipeline.load(ENCODER_REASON_PATH)
        trained = {
            "binary_model": binary_model, "binary_pipeline": binary_pipeline,
            "reason_model": reason_model, "reason_pipeline": reason_pipeline,
        }
    else:
        print("\n[2/4] Training models...")
        # Split: 80% train, 20% test (held out for evaluation)
        train_df, test_df = train_test_split(
            df, test_size=0.20, random_state=RANDOM_SEED, stratify=df["denied"]
        )
        print(f"  Train: {len(train_df):,}  |  Test: {len(test_df):,}")

        from train import train
        trained = train(train_df)

        # Save train score distribution for PSI monitoring
        X_train = trained["binary_pipeline"].transform(train_df)
        train_scores = trained["binary_model"].predict_proba(X_train)[:, 1]
        np.save(os.path.join(ARTIFACTS_DIR, "train_score_distribution.npy"), train_scores)

        # ── Step 3: Evaluate ─────────────────────────────────────────────────
        print("\n[3/4] Evaluating on held-out test set...")
        from evaluate import evaluate
        report = evaluate(test_df, trained)

        print("\n  ── Key Metrics ──────────────────────────────────────────────")
        print(f"     ROC-AUC    : {report['roc_auc']:.4f}")
        print(f"     Gini       : {report['gini']:.4f}")
        print(f"     KS         : {report['ks_statistic']:.4f}")
        print(f"     Brier      : {report['brier_score']:.4f}")
        print(f"     Top Decile Lift : {report['top_decile_lift']:.2f}x")
        print(f"     Est. Rework Savings (top decile): ${report['estimated_rework_savings_top_decile']:,}")
        print()
        for flag in report["health_flags"]:
            status = "✅" if flag.startswith("PASS") else ("⚠️ " if flag.startswith("WARN") else "❌")
            print(f"     {status}  {flag}")

    # ── Step 4: Score fresh batch ─────────────────────────────────────────────
    print("\n[4/4] Scoring fresh claims batch (simulated today's queue)...")
    from data_generator import generate_claims as gen
    batch_df = gen(n=1_000, seed=RANDOM_SEED + 99)
    # Remove targets for scoring (pretend we don't know outcomes)
    score_input = batch_df.drop(columns=["denied", "denial_reason"], errors="ignore")

    from score import score
    scored_df = score(score_input)

    total = time.time() - t_start
    print(f"\n✅  Pipeline complete in {total:.0f}s")
    print(f"    Scored claims → data/scored/")
    print(f"    Evaluation    → reports/evaluation_report.json")
    print(f"    Plots         → reports/plots/")
    print(f"\n    Launch dashboard: streamlit run dashboard.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Denial Prediction E2E Pipeline")
    parser.add_argument("--score-only", action="store_true", help="Skip training, score only")
    args = parser.parse_args()

    os.chdir(SCRIPT_DIR)
    run_pipeline(score_only=args.score_only)
