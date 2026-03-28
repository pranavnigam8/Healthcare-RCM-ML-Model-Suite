"""
evaluate.py — Model evaluation: AUC, KS statistic, lift curves, calibration, SHAP.

Outputs:
  reports/evaluation_report.json    — All scalar metrics
  reports/decile_lift_table.csv     — Decile lift table for ops team
  reports/plots/                    — ROC, PR, reliability, SHAP plots
"""

import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve

from config import (
    TARGET_COL, REPORTS_DIR, ARTIFACTS_DIR,
    MIN_AUC, TARGET_AUC, MIN_KS, TARGET_KS, MAX_BRIER,
)

warnings.filterwarnings("ignore")

PLOTS_DIR = os.path.join(REPORTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ─── Core Metrics ─────────────────────────────────────────────────────────────

def compute_ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> tuple:
    """
    Kolmogorov-Smirnov statistic: max separation between CDF of payers and non-payers.
    Returns KS value and the threshold where it peaks.
    """
    df = pd.DataFrame({"y": y_true, "score": y_score}).sort_values("score")
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos

    cumpos = df["y"].cumsum() / n_pos
    cumneg = (1 - df["y"]).cumsum() / n_neg

    ks_series = np.abs(cumpos.values - cumneg.values)
    ks_idx = np.argmax(ks_series)
    ks_stat = ks_series[ks_idx]
    ks_threshold = df["score"].iloc[ks_idx]

    return float(ks_stat), float(ks_threshold)


def compute_decile_lift(y_true: np.ndarray, y_score: np.ndarray) -> pd.DataFrame:
    """
    Decile lift table: key operational output for the collections team.
    Decile 1 = highest scores (most likely to pay).
    """
    df = pd.DataFrame({"y": y_true, "score": y_score})
    df["decile"] = pd.qcut(df["score"], q=10, labels=False, duplicates="drop")
    df["decile"] = 9 - df["decile"]  # flip: decile 1 = highest score

    total_positives = y_true.sum()

    rows = []
    cumulative_captured = 0
    for d in range(10):
        bucket = df[df["decile"] == d]
        n = len(bucket)
        n_pos = bucket["y"].sum()
        cumulative_captured += n_pos

        rows.append({
            "decile": d + 1,
            "n_accounts": n,
            "n_payers": int(n_pos),
            "pct_of_accounts": n / len(df),
            "pct_payers_in_decile": n_pos / n if n > 0 else 0,
            "cumulative_payers_captured": cumulative_captured,
            "cumulative_capture_rate": cumulative_captured / total_positives,
            "lift": (n_pos / n) / (total_positives / len(df)) if n > 0 else 0,
        })

    return pd.DataFrame(rows)


def compute_gini(auc: float) -> float:
    return 2 * auc - 1


def estimate_collections_roi(
    y_true: np.ndarray,
    y_score: np.ndarray,
    avg_balance: float = 1200,
    cost_per_account: float = 45,
    top_decile_frac: float = 0.10,
) -> dict:
    """Estimate dollar lift from prioritizing top-decile accounts."""
    n = len(y_true)
    top_n = int(n * top_decile_frac)

    sorted_idx = np.argsort(y_score)[::-1]
    top_payers = y_true[sorted_idx[:top_n]].mean()
    random_payers = y_true.mean()

    roi_model = top_payers * avg_balance - cost_per_account
    roi_random = random_payers * avg_balance - cost_per_account
    lift_dollars = (roi_model - roi_random) * top_n

    return {
        "top_decile_collection_rate": float(top_payers),
        "random_collection_rate": float(random_payers),
        "roi_per_account_model": float(roi_model),
        "roi_per_account_random": float(roi_random),
        "dollar_lift_top_decile": float(lift_dollars),
        "n_accounts_worked": top_n,
    }


# ─── Plots ────────────────────────────────────────────────────────────────────

def plot_roc_pr(y_true: np.ndarray, y_score: np.ndarray, auc: float, pr_auc: float):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    axes[0].plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve — Propensity to Pay")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # PR
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    axes[1].plot(rec, prec, color="darkorange", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].axhline(y=y_true.mean(), color="k", linestyle="--", lw=1, label="Baseline")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_pr_curve.png"), dpi=150)
    plt.close()
    print("  Saved: roc_pr_curve.png")


def plot_lift_curve(lift_table: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Cumulative capture rate
    axes[0].bar(lift_table["decile"], lift_table["cumulative_capture_rate"],
                color="steelblue", edgecolor="white")
    axes[0].plot([1, 10], [0.1, 1.0], "k--", lw=1.5, label="Random baseline")
    axes[0].set_xticks(lift_table["decile"])
    axes[0].set_xlabel("Decile (1 = Highest Propensity)")
    axes[0].set_ylabel("Cumulative % of Payers Captured")
    axes[0].set_title("Cumulative Gains Chart")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Lift by decile
    axes[1].bar(lift_table["decile"], lift_table["lift"],
                color="darkorange", edgecolor="white")
    axes[1].axhline(y=1.0, color="k", linestyle="--", lw=1.5, label="Baseline (lift=1)")
    axes[1].set_xticks(lift_table["decile"])
    axes[1].set_xlabel("Decile (1 = Highest Propensity)")
    axes[1].set_ylabel("Lift")
    axes[1].set_title("Lift by Decile")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "lift_curve.png"), dpi=150)
    plt.close()
    print("  Saved: lift_curve.png")


def plot_calibration(y_true: np.ndarray, y_score: np.ndarray):
    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(prob_pred, prob_true, "s-", color="steelblue", label="Calibrated model")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (Actual Pay Rate)")
    ax.set_title("Calibration (Reliability) Diagram")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "calibration.png"), dpi=150)
    plt.close()
    print("  Saved: calibration.png")


def plot_score_distribution(y_true: np.ndarray, y_score: np.ndarray):
    df = pd.DataFrame({"score": y_score, "paid": y_true.astype(str)})
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, color in [("1", "steelblue"), ("0", "salmon")]:
        subset = df[df["paid"] == label]["score"]
        ax.hist(subset, bins=40, alpha=0.6, color=color,
                label="Paid" if label == "1" else "Did Not Pay", density=True)
    ax.set_xlabel("Propensity Score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution by Payment Outcome")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "score_distribution.png"), dpi=150)
    plt.close()
    print("  Saved: score_distribution.png")


def plot_shap(base_model, X_test: np.ndarray, feature_names: list, n_samples: int = 2000):
    """SHAP analysis on the raw LightGBM model (before isotonic calibration wrapper)."""
    print("  Computing SHAP values...")
    sample_idx = np.random.choice(len(X_test), min(n_samples, len(X_test)), replace=False)
    X_sample = X_test[sample_idx]

    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        shap_vals = shap_values[1]  # positive class
    else:
        shap_vals = shap_values

    # Global bar chart
    shap.summary_plot(
        shap_vals, X_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=20,
    )
    plt.title("SHAP Feature Importance (mean |SHAP|)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "shap_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: shap_importance.png")

    # Beeswarm
    shap.summary_plot(
        shap_vals, X_sample,
        feature_names=feature_names,
        show=False,
        max_display=20,
    )
    plt.title("SHAP Beeswarm — Direction of Effects")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "shap_beeswarm.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: shap_beeswarm.png")

    return shap_vals, sample_idx


# ─── Main Evaluation ──────────────────────────────────────────────────────────

def evaluate(test_df: pd.DataFrame, base_model, pipeline, save_report: bool = True):
    """
    Run full evaluation suite on out-of-time test set.

    Args:
        test_df: Test dataframe with 'predicted_proba' column already added
        base_model: Raw LightGBM model (for SHAP)
        pipeline: Fitted PropensityFeaturePipeline (for feature names)
    """
    print("\n=== Model Evaluation ===")

    y_true = test_df[TARGET_COL].values
    y_score = test_df["predicted_proba"].values
    feature_names = pipeline.get_feature_names()

    # Core metrics
    auc = roc_auc_score(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    brier = brier_score_loss(y_true, y_score)
    gini = compute_gini(auc)
    ks_stat, ks_threshold = compute_ks_statistic(y_true, y_score)

    print(f"  ROC-AUC:       {auc:.4f}  (target >= {TARGET_AUC}, min >= {MIN_AUC})")
    print(f"  PR-AUC:        {pr_auc:.4f}")
    print(f"  Gini:          {gini:.4f}")
    print(f"  KS Statistic:  {ks_stat:.4f}  (target >= {TARGET_KS}, min >= {MIN_KS})")
    print(f"  KS Threshold:  {ks_threshold:.4f}")
    print(f"  Brier Score:   {brier:.4f}  (target < {MAX_BRIER})")
    print(f"  Base Rate:     {y_true.mean():.1%}")

    # Decile lift
    lift_table = compute_decile_lift(y_true, y_score)
    lift_d1 = lift_table.loc[lift_table["decile"] == 1, "lift"].values[0]
    print(f"\n  Decile 1 Lift: {lift_d1:.2f}x")
    print("\n  Decile Lift Table:")
    print(lift_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ROI estimate
    roi = estimate_collections_roi(y_true, y_score)
    print(f"\n  Collections ROI (top 10%):")
    print(f"    Model collection rate:  {roi['top_decile_collection_rate']:.1%}")
    print(f"    Random collection rate: {roi['random_collection_rate']:.1%}")
    print(f"    Dollar lift (top decile): ${roi['dollar_lift_top_decile']:,.0f}")

    # Model health flags
    flags = []
    if auc < MIN_AUC:
        flags.append(f"FAIL: AUC {auc:.4f} < {MIN_AUC}")
    if auc < TARGET_AUC:
        flags.append(f"WARN: AUC {auc:.4f} below target {TARGET_AUC}")
    if ks_stat < MIN_KS:
        flags.append(f"FAIL: KS {ks_stat:.4f} < {MIN_KS}")
    if brier > MAX_BRIER:
        flags.append(f"WARN: Brier {brier:.4f} > {MAX_BRIER}")
    if not flags:
        flags.append("PASS: All metrics within acceptable thresholds")
    print(f"\n  Health: {' | '.join(flags)}")

    # Plots
    print("\nGenerating plots...")
    plot_roc_pr(y_true, y_score, auc, pr_auc)
    plot_lift_curve(lift_table)
    plot_calibration(y_true, y_score)
    plot_score_distribution(y_true, y_score)

    # SHAP (need raw feature matrix)
    X_test_raw = test_df.drop(columns=[TARGET_COL, "predicted_proba"], errors="ignore")
    X_test = pipeline.transform(X_test_raw)
    shap_vals, sample_idx = plot_shap(base_model, X_test, feature_names)

    # Save report
    report = {
        "model_version": "hgbt_v1.0",
        "n_test_accounts": int(len(test_df)),
        "base_rate": float(y_true.mean()),
        "roc_auc": float(auc),
        "pr_auc": float(pr_auc),
        "gini": float(gini),
        "ks_statistic": float(ks_stat),
        "ks_threshold": float(ks_threshold),
        "brier_score": float(brier),
        "decile_1_lift": float(lift_d1),
        "decile_2_lift": float(lift_table.loc[lift_table["decile"] == 2, "lift"].values[0]),
        "decile_3_lift": float(lift_table.loc[lift_table["decile"] == 3, "lift"].values[0]),
        "collections_roi": roi,
        "health_flags": flags,
        "top_features_by_shap": (
            pd.DataFrame({
                "feature": feature_names,
                "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
            })
            .sort_values("mean_abs_shap", ascending=False)
            .head(10)["feature"]
            .tolist()
        ),
    }

    if save_report:
        report_path = os.path.join(REPORTS_DIR, "evaluation_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        lift_table.to_csv(
            os.path.join(REPORTS_DIR, "decile_lift_table.csv"), index=False
        )
        print(f"\nReport saved to {report_path}")

    return report, lift_table


if __name__ == "__main__":
    import joblib
    from feature_engineering import PropensityFeaturePipeline

    test_df = pd.read_csv(f"{ARTIFACTS_DIR}/test_set_with_preds.csv", parse_dates=["service_date"])
    model = joblib.load(f"{ARTIFACTS_DIR}/model_hgbt_v1.pkl")
    base_model = model.base_model if hasattr(model, "base_model") else model
    pipeline = PropensityFeaturePipeline.load()

    evaluate(test_df, base_model, pipeline)
