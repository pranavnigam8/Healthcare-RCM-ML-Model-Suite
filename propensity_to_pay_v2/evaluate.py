"""P2P v2 Evaluation — metrics, plots, decile lift, SHAP."""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore")

from config import ARTIFACT_DIR, REPORT_DIR, ALL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES

PLOT_DIR = os.path.join(REPORT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

DARK = "#0f1117"
ACCENT = "#4f8ef7"
plt.rcParams.update({"figure.facecolor": DARK, "axes.facecolor": DARK,
                     "axes.edgecolor": "#555", "text.color": "white",
                     "axes.labelcolor": "white", "xtick.color": "white",
                     "ytick.color": "white", "grid.color": "#333",
                     "font.size": 11})


def evaluate(model, pipeline, test_df: pd.DataFrame):
    X_te = pipeline.transform(test_df)
    y    = test_df["actual"].values
    prob = model.predict_proba(X_te)[:, 1]

    auc  = roc_auc_score(y, prob)
    ap   = average_precision_score(y, prob)
    gini = 2 * auc - 1
    ks   = _ks_stat(y, prob)

    print(f"\n── P2P v2 Evaluation ─────────────────────────────────────────")
    print(f"  ROC-AUC : {auc:.4f}   Gini: {gini:.4f}")
    print(f"  Avg Prec: {ap:.4f}   KS  : {ks:.4f}")

    _plot_roc_pr(y, prob, auc, ap)
    _plot_calibration(y, prob)
    _plot_score_dist(prob)
    _plot_shap(model, pipeline, test_df, X_te)
    lift_df = _decile_lift(y, prob)
    _plot_lift(lift_df)

    report = {
        "model": "P2P v2",
        "roc_auc": round(auc, 4),
        "gini": round(gini, 4),
        "ks_stat": round(ks, 4),
        "avg_precision": round(ap, 4),
        "top_decile_lift": round(lift_df.iloc[0]["lift"], 2),
    }
    with open(os.path.join(REPORT_DIR, "evaluation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    lift_df.to_csv(os.path.join(REPORT_DIR, "decile_lift_table.csv"), index=False)
    print(f"  Top-decile lift: {report['top_decile_lift']}x")
    print(f"  Reports → {REPORT_DIR}")
    return report


def _ks_stat(y, prob):
    fpr, tpr, _ = roc_curve(y, prob)
    return float(np.max(tpr - fpr))


def _plot_roc_pr(y, prob, auc, ap):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fpr, tpr, _ = roc_curve(y, prob)
    axes[0].plot(fpr, tpr, color=ACCENT, lw=2, label=f"AUC={auc:.3f}")
    axes[0].plot([0,1],[0,1], "--", color="#555")
    axes[0].set(title="ROC Curve", xlabel="FPR", ylabel="TPR")
    axes[0].legend()
    prec, rec, _ = precision_recall_curve(y, prob)
    axes[1].plot(rec, prec, color="#f78c4f", lw=2, label=f"AP={ap:.3f}")
    axes[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "roc_pr_curve.png"), dpi=120)
    plt.close(fig)


def _plot_calibration(y, prob):
    fig, ax = plt.subplots(figsize=(7, 5))
    frac, mean_pred = calibration_curve(y, prob, n_bins=10)
    ax.plot(mean_pred, frac, "o-", color=ACCENT, label="P2P v2")
    ax.plot([0,1],[0,1], "--", color="#555", label="Perfect")
    ax.set(title="Calibration Curve", xlabel="Mean Predicted", ylabel="Fraction Positive")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "calibration.png"), dpi=120)
    plt.close(fig)


def _plot_score_dist(prob):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(prob, bins=50, color=ACCENT, alpha=0.8, edgecolor="#333")
    ax.axvline(0.65, color="#e74c3c", lw=1.5, label="HIGH tier ≥0.65")
    ax.axvline(0.35, color="#f39c12", lw=1.5, label="MEDIUM tier ≥0.35")
    ax.set(title="Score Distribution", xlabel="Predicted Probability", ylabel="Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "score_distribution.png"), dpi=120)
    plt.close(fig)


def _plot_shap(model, pipeline, test_df, X_te):
    try:
        explainer   = shap.TreeExplainer(model.base_model)
        shap_values = explainer.shap_values(X_te[:2000])
        feat_names  = ALL_FEATURES

        fig, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(shap_values, X_te[:2000], feature_names=feat_names,
                          show=False, plot_type="bar")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "shap_importance.png"), dpi=120, bbox_inches="tight")
        plt.close()

        fig2, ax2 = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_te[:2000], feature_names=feat_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "shap_beeswarm.png"), dpi=120, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"  SHAP skipped: {e}")


def _decile_lift(y, prob):
    df = pd.DataFrame({"y": y, "prob": prob})
    df["decile"] = pd.qcut(df["prob"], 10, labels=False, duplicates="drop")
    df["decile"] = 9 - df["decile"]
    base = y.mean()
    rows = []
    for d in sorted(df["decile"].unique()):
        s = df[df["decile"] == d]
        rows.append({
            "decile": int(d) + 1,
            "n": len(s),
            "n_paid": int(s["y"].sum()),
            "paid_rate": round(s["y"].mean(), 4),
            "avg_score": round(s["prob"].mean(), 4),
            "lift": round(s["y"].mean() / base, 2),
        })
    return pd.DataFrame(rows)


def _plot_lift(lift_df):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(lift_df["decile"], lift_df["lift"], color=ACCENT, alpha=0.85)
    ax.axhline(1.0, color="#e74c3c", lw=1.5, ls="--", label="Baseline")
    ax.set(title="Decile Lift Chart", xlabel="Decile (1=Highest Score)", ylabel="Lift")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "lift_curve.png"), dpi=120)
    plt.close(fig)
