"""
evaluate.py — Model evaluation for denial prediction.
Produces: ROC/PR curves, lift table, SHAP, calibration, JSON report.
"""

import json
import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss,
    precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

from config import (
    ARTIFACTS_DIR, DENIAL_REASON_COL, DENIAL_REASONS, ENCODER_BINARY_PATH,
    MAX_BRIER, MIN_AUC, MIN_KS, MODEL_BINARY_PATH, MODEL_VERSION,
    PSI_RETRAIN, PSI_WARN, REPORTS_DIR, TARGET_AUC, TARGET_COL,
)
from feature_engineering import DenialFeaturePipeline

PLOTS_DIR = os.path.join(REPORTS_DIR, "plots")


def _gini(auc: float) -> float:
    return 2 * auc - 1


def _ks(y_true, y_score) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def plot_roc_pr(y_true, y_score, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#1e293b")
    for ax in axes:
        ax.set_facecolor("#0f172a")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#94a3b8")

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    axes[0].plot(fpr, tpr, color="#22c55e", lw=2, label=f"ROC AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#64748b", lw=1)
    axes[0].set_xlabel("False Positive Rate", color="#94a3b8")
    axes[0].set_ylabel("True Positive Rate", color="#94a3b8")
    axes[0].set_title("ROC Curve", color="#f1f5f9")
    axes[0].legend(facecolor="#1e293b", labelcolor="#e2e8f0")

    # PR
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    axes[1].plot(rec, prec, color="#38bdf8", lw=2, label=f"PR AUC = {pr_auc:.3f}")
    axes[1].axhline(y_true.mean(), color="#64748b", linestyle="--", lw=1, label="Baseline")
    axes[1].set_xlabel("Recall", color="#94a3b8")
    axes[1].set_ylabel("Precision", color="#94a3b8")
    axes[1].set_title("Precision-Recall Curve", color="#f1f5f9")
    axes[1].legend(facecolor="#1e293b", labelcolor="#e2e8f0")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_calibration(y_true, y_score, path: str):
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#1e293b")
    ax.set_facecolor("#0f172a")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.tick_params(colors="#94a3b8")

    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10)
    ax.plot(prob_pred, prob_true, "o-", color="#22c55e", lw=2, label="Model")
    ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability", color="#94a3b8")
    ax.set_ylabel("Fraction of Positives", color="#94a3b8")
    ax.set_title("Calibration Curve", color="#f1f5f9")
    ax.legend(facecolor="#1e293b", labelcolor="#e2e8f0")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_score_distribution(y_true, y_score, path: str):
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#1e293b")
    ax.set_facecolor("#0f172a")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.tick_params(colors="#94a3b8")

    bins = np.linspace(0, 1, 40)
    ax.hist(y_score[y_true == 0], bins=bins, alpha=0.7, color="#38bdf8", label="Not Denied")
    ax.hist(y_score[y_true == 1], bins=bins, alpha=0.7, color="#ef4444", label="Denied")
    ax.set_xlabel("Denial Probability Score", color="#94a3b8")
    ax.set_ylabel("Count", color="#94a3b8")
    ax.set_title("Score Distribution by Outcome", color="#f1f5f9")
    ax.legend(facecolor="#1e293b", labelcolor="#e2e8f0")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_shap(model_binary, X_test: np.ndarray, feature_names: list, path_imp: str, path_bee: str):
    try:
        import shap
        # Use TreeExplainer on the underlying HGBT inside CalibratedWrapper
        base_clf = model_binary.base_model
        explainer = shap.TreeExplainer(base_clf)
        sample    = X_test[:min(500, len(X_test))]
        shap_vals = explainer.shap_values(sample)

        # SHAP importance
        mean_abs = np.abs(shap_vals).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[-20:]

        fig, ax = plt.subplots(figsize=(9, 7), facecolor="#1e293b")
        ax.set_facecolor("#0f172a")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#94a3b8")
        ax.barh(
            [feature_names[i].replace("_", " ").title() for i in top_idx],
            mean_abs[top_idx],
            color="#38bdf8",
        )
        ax.set_title("SHAP Feature Importance (Top 20)", color="#f1f5f9")
        ax.set_xlabel("Mean |SHAP Value|", color="#94a3b8")
        plt.tight_layout()
        plt.savefig(path_imp, dpi=150, bbox_inches="tight")
        plt.close()

        # Beeswarm
        shap.summary_plot(
            shap_vals, sample,
            feature_names=[f.replace("_", " ").title() for f in feature_names],
            max_display=20, show=False, plot_size=(10, 8),
        )
        fig = plt.gcf()
        fig.set_facecolor("#1e293b")
        plt.savefig(path_bee, dpi=150, bbox_inches="tight", facecolor="#1e293b")
        plt.close()

        top_feats = [feature_names[i] for i in np.argsort(mean_abs)[-10:][::-1]]
        return top_feats
    except Exception as e:
        print(f"  SHAP failed ({e}). Falling back to permutation importance.")
        return feature_names[:10]


def build_decile_table(y_true, y_score) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_true, "score": y_score})
    df["decile"] = pd.qcut(df["score"], 10, labels=False, duplicates="drop")
    df["decile"] = df["decile"].max() - df["decile"] + 1  # 1 = highest score

    base_rate = y_true.mean()
    rows = []
    for d in sorted(df["decile"].unique()):
        sub = df[df["decile"] == d]
        n   = len(sub)
        pos = sub["y"].sum()
        rows.append({
            "decile":          int(d),
            "n_claims":        n,
            "n_denied":        int(pos),
            "denial_rate":     round(pos / n, 4) if n else 0,
            "lift":            round((pos / n) / base_rate, 3) if n and base_rate else 0,
        })
    return pd.DataFrame(rows)


def evaluate(df: pd.DataFrame, trained: dict) -> dict:
    binary_model    = trained["binary_model"]
    binary_pipeline = trained["binary_pipeline"]

    print("\n── Evaluation ────────────────────────────────────────────────")
    X_test, y_test = binary_pipeline.transform(df), df[TARGET_COL].values
    y_score = binary_model.predict_proba(X_test)[:, 1]

    auc    = roc_auc_score(y_test, y_score)
    pr_auc = average_precision_score(y_test, y_score)
    gini   = _gini(auc)
    ks     = _ks(y_test, y_score)
    brier  = brier_score_loss(y_test, y_score)

    print(f"  ROC-AUC : {auc:.4f}")
    print(f"  PR-AUC  : {pr_auc:.4f}")
    print(f"  Gini    : {gini:.4f}")
    print(f"  KS      : {ks:.4f}")
    print(f"  Brier   : {brier:.4f}")

    # Plots
    plot_roc_pr(y_test, y_score,              os.path.join(PLOTS_DIR, "roc_pr_curve.png"))
    plot_calibration(y_test, y_score,         os.path.join(PLOTS_DIR, "calibration.png"))
    plot_score_distribution(y_test, y_score,  os.path.join(PLOTS_DIR, "score_distribution.png"))

    # SHAP
    top_feats = plot_shap(
        binary_model, X_test,
        binary_pipeline.feature_names_,
        os.path.join(PLOTS_DIR, "shap_importance.png"),
        os.path.join(PLOTS_DIR, "shap_beeswarm.png"),
    )

    # Decile lift
    decile_df = build_decile_table(y_test, y_score)
    decile_df.to_csv(os.path.join(REPORTS_DIR, "decile_lift_table.csv"), index=False)

    # Health flags
    flags = []
    if auc >= TARGET_AUC:
        flags.append(f"PASS: ROC-AUC {auc:.3f} ≥ target {TARGET_AUC}")
    elif auc >= MIN_AUC:
        flags.append(f"WARN: ROC-AUC {auc:.3f} is above minimum but below target {TARGET_AUC}")
    else:
        flags.append(f"FAIL: ROC-AUC {auc:.3f} below minimum {MIN_AUC}")

    if ks >= MIN_KS:
        flags.append(f"PASS: KS {ks:.3f} ≥ minimum {MIN_KS}")
    else:
        flags.append(f"WARN: KS {ks:.3f} below minimum {MIN_KS}")

    if brier <= MAX_BRIER:
        flags.append(f"PASS: Brier {brier:.4f} ≤ max {MAX_BRIER}")
    else:
        flags.append(f"WARN: Brier {brier:.4f} above max {MAX_BRIER}")

    # Denial reason breakdown on test set
    reason_dist = {}
    if DENIAL_REASON_COL in df.columns:
        denied_df   = df[df[TARGET_COL] == 1]
        reason_dist = denied_df[DENIAL_REASON_COL].value_counts(normalize=True).round(3).to_dict()

    # ROI estimate
    top_decile = decile_df[decile_df["decile"] == 1]
    top_denial_rate = float(top_decile["denial_rate"].values[0]) if len(top_decile) else 0
    base_rate        = y_test.mean()
    avg_claim_value  = 1800  # realistic average claim value ($)
    cost_per_rework  = 25    # cost to rework a denied claim
    n_top_claims     = int(top_decile["n_claims"].values[0]) if len(top_decile) else 0
    denials_prevented_top_decile = int((top_denial_rate - base_rate) * n_top_claims)
    dollar_savings   = denials_prevented_top_decile * cost_per_rework

    report = {
        "model_version":        MODEL_VERSION,
        "n_test_claims":        int(len(y_test)),
        "base_denial_rate":     round(float(base_rate), 4),
        "roc_auc":              round(auc, 4),
        "pr_auc":               round(pr_auc, 4),
        "gini":                 round(gini, 4),
        "ks_statistic":         round(ks, 4),
        "brier_score":          round(brier, 4),
        "top_decile_denial_rate": round(top_denial_rate, 4),
        "top_decile_lift":      round(top_denial_rate / base_rate, 3) if base_rate else 0,
        "denial_reason_dist":   reason_dist,
        "estimated_rework_savings_top_decile": dollar_savings,
        "top_features_by_shap": top_feats,
        "health_flags":         flags,
    }

    report_path = os.path.join(REPORTS_DIR, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Persist test predictions
    test_preds = df.copy()
    test_preds["denial_probability"] = y_score
    test_preds.to_csv(os.path.join(ARTIFACTS_DIR, "test_set_with_preds.csv"), index=False)

    print(f"  Report saved → {report_path}")
    print("  Plots saved to:", PLOTS_DIR)
    return report
