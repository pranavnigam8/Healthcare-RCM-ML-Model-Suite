"""
run.py — Local runner for the Unified RCM Scoring Pipeline.
Uses synthetic data from both generators to simulate a real scoring batch.

Usage:
  python run.py                    # score 1,000 accounts + 3,000 claims
  python run.py --accounts 5000 --claims 15000
"""

import argparse
import importlib.util
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
# unified_scorer must be first so its config.py wins over sub-module configs
sys.path.insert(0, BASE)

from pipeline import run_unified_pipeline


def _import_in_dir(src_dir: str, module_name: str):
    """
    Import `module_name` from `src_dir`, temporarily making that directory's
    config.py visible as 'config' so intra-module imports resolve correctly.
    Restores sys.modules and sys.path state after loading.
    """
    saved_path   = sys.path[:]
    saved_config = sys.modules.pop("config", None)
    # Also evict any previously cached data_generator from another src dir
    sys.modules.pop(module_name, None)

    sys.path.insert(0, src_dir)
    try:
        module = importlib.import_module(module_name)
    finally:
        sys.path[:] = saved_path
        # Restore unified_scorer config (or re-import it)
        if saved_config is not None:
            sys.modules["config"] = saved_config
        else:
            sys.modules.pop("config", None)
    return module


def generate_synthetic_batch(n_accounts: int, n_claims: int):
    """Generate synthetic accounts + claims for local testing."""
    import numpy as np

    # ── Accounts (P2P) ────────────────────────────────────────────────────────
    print(f"  Generating {n_accounts:,} synthetic accounts...")
    p2p_gen      = _import_in_dir(os.path.join(ROOT, "propensity_to_pay"), "data_generator")
    accounts_raw = p2p_gen.generate_all(n=n_accounts, seed=2026)
    # Remove target columns — simulating inference, not training
    accounts_df  = accounts_raw.drop(columns=["paid_within_90_days"], errors="ignore")

    # ── Claims (Denial) ───────────────────────────────────────────────────────
    print(f"  Generating {n_claims:,} synthetic claims...")
    denial_gen = _import_in_dir(os.path.join(ROOT, "denial_prediction"), "data_generator")
    claims_raw = denial_gen.generate_claims(n=n_claims, seed=2027)
    claims_df  = claims_raw.drop(
        columns=["denied", "denial_reason"], errors="ignore"
    )

    # ── Link accounts → claims via patient_id ─────────────────────────────────
    # ~70% of accounts have at least one claim; accounts without claims get
    # null denial scores in the final output (expected in RCM — self-pay only)
    rng = np.random.default_rng(42)
    account_pids = accounts_df["patient_id"].values
    # Assign each claim a patient_id from the accounts pool (70% overlap)
    linked_pids  = rng.choice(account_pids, size=int(n_claims * 0.70), replace=True)
    unlinked     = [f"PAT-{rng.integers(900000, 999999):08d}"
                    for _ in range(n_claims - len(linked_pids))]
    all_pids     = list(linked_pids) + unlinked
    rng.shuffle(all_pids)
    claims_df    = claims_df.copy()
    claims_df["patient_id"] = all_pids

    print(f"  Linked: {len(linked_pids):,} claims → existing patients  |  "
          f"Unlinked: {len(unlinked):,} claims")

    return accounts_df, claims_df


def main():
    parser = argparse.ArgumentParser(description="Unified RCM Scoring Pipeline — Local Runner")
    parser.add_argument("--accounts", type=int, default=1_000, help="Number of accounts to score")
    parser.add_argument("--claims",   type=int, default=3_000, help="Number of claims to score")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  Unified RCM Scoring Pipeline — Local Test Run")
    print("="*60)

    accounts_df, claims_df = generate_synthetic_batch(args.accounts, args.claims)
    unified_df = run_unified_pipeline(accounts_df, claims_df)

    # Quick summary
    print("\nTop 10 accounts by combined priority:\n")
    cols = ["account_id", "patient_id", "combined_priority_tier",
            "combined_priority_score", "propensity_score",
            "max_denial_probability", "self_pay_balance",
            "p2p_expected_payment", "unified_action"]
    cols = [c for c in cols if c in unified_df.columns]
    print(unified_df.sort_values("combined_priority_score", ascending=False)[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
