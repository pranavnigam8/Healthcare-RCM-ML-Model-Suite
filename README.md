# Healthcare RCM ML Model Suite

A production-grade Revenue Cycle Management (RCM) machine learning pipeline for US healthcare backoffice operations. Built with scikit-learn, Optuna, and SHAP — designed for real-world integration with Celonis Process Mining.

## Models

### 1. Propensity to Pay (P2P)
> Predicts the probability that a self-pay patient will pay their balance within 90 days.

- **Algorithm**: `HistGradientBoostingClassifier` + Isotonic calibration
- **Training data**: 50K synthetic patients (Epic + 835 + payment history features)
- **Performance**: ROC-AUC 0.809 | Gini 0.618 | KS 0.473 | Top-decile lift 4.0×
- **Output**: Propensity score (0–1), risk tier (HIGH/MEDIUM/LOW/DO_NOT_CONTACT), recommended action
- **Dashboard**: Streamlit ops dashboard (port 8501)

### 2. Denial Prediction
> Predicts the probability a claim will be denied before submission, plus the most likely denial reason.

- **Algorithm**: Two-model cascade — binary denial classifier + 8-class reason classifier
- **Training data**: 50K synthetic claims (14 payers, 8 CARC-based denial reasons)
- **Performance**: ROC-AUC 0.872 | Gini 0.744 | KS 0.603 | Top-decile lift 4.96×
- **Output**: Denial probability, risk tier (HIGH/MEDIUM/LOW/CLEAR), top-3 denial reasons with probabilities
- **Dashboard**: Streamlit ops dashboard (port 8502)

### 3. Unified Scorer
> Runs all accounts through P2P and all claims through Denial in a single batch, joins at patient level, and produces a combined priority score for the entire AR queue.

- **Combined score**: `0.60 × propensity_score + 0.40 × (1 − max_denial_probability)`
- **Output tiers**: HIGH / MEDIUM / LOW / MONITOR
- **Unified action**: Priority-ordered action combining both signals
- **Celonis integration**: Push scores as Augmented Attributes via PyCelonis

---

## Project Structure

```
.
├── propensity_to_pay/
│   ├── config.py               # Feature lists, thresholds, tier/action logic
│   ├── data_generator.py       # 50K synthetic patients (Epic + 835 + payments)
│   ├── feature_engineering.py  # PropensityFeaturePipeline (target encoding, OHE, scaling)
│   ├── train.py                # HGBT + Optuna tuning + Isotonic calibration
│   ├── evaluate.py             # ROC/PR, calibration, SHAP, decile lift, JSON report
│   ├── score.py                # Daily batch scoring with PSI drift monitoring
│   ├── main.py                 # E2E orchestrator
│   ├── dashboard.py            # 5-page Streamlit dashboard (port 8501)
│   └── artifacts/              # Trained model + encoder + train distribution
│
├── denial_prediction/
│   ├── config.py               # 14 payers, 8 CARC reasons, CPT risk profiles
│   ├── data_generator.py       # 50K synthetic claims (12% denial rate, brentq calibrated)
│   ├── feature_engineering.py  # DenialFeaturePipeline
│   ├── train.py                # Binary + reason cascade, Isotonic calibration
│   ├── evaluate.py             # Full evaluation suite + SHAP
│   ├── score.py                # Pre-submission scoring, reason flagging, PSI
│   ├── main.py                 # E2E orchestrator
│   ├── dashboard.py            # 5-page Streamlit dashboard (port 8502)
│   └── artifacts/              # 4 model artifacts (binary + reason × model + encoder)
│
└── unified_scorer/
    ├── config.py               # Paths, weights (60/40), combined tiers, Celonis config
    ├── artifact_loader.py      # Loads all 6 artifacts (joblib + pickle), context-safe
    ├── p2p_scorer.py           # Wraps P2P pipeline → account-level scores
    ├── denial_scorer.py        # Wraps Denial pipeline → claim-level scores
    ├── aggregator.py           # Rolls claim scores up to patient_id level
    ├── combined_scorer.py      # Computes combined priority score + unified action
    ├── pipeline.py             # run_unified_pipeline() — 5-step orchestrator
    ├── run.py                  # Local test runner (synthetic data)
    └── celonis_notebook.py     # PyCelonis ML Workbench notebook (pull → score → push)
```

---

## Quick Start

### 1. Train both models

```bash
# Train P2P model
python propensity_to_pay/main.py

# Train Denial model
python denial_prediction/main.py
```

### 2. Run the unified scoring pipeline

```bash
# Score 1,000 accounts + 3,000 claims (default)
python unified_scorer/run.py

# Custom batch size
python unified_scorer/run.py --accounts 5000 --claims 15000
```

### 3. Launch dashboards

```bash
# P2P operations dashboard
streamlit run propensity_to_pay/dashboard.py --server.port 8501

# Denial prediction dashboard
streamlit run denial_prediction/dashboard.py --server.port 8502
```

---

## Output Files

Each pipeline run produces:

| File | Contents |
|---|---|
| `unified_scored_YYYYMMDD.csv` | Full scored dataset (30+ columns) |
| `celonis_push_YYYYMMDD.csv` | 14-column Celonis Augmented Attributes subset |
| `scored_claims_YYYYMMDD.csv` | Claim-level denial scores |
| `unified_monitoring_YYYYMMDD.json` | Pipeline health metrics + tier counts |

---

## Celonis Integration

See `unified_scorer/celonis_notebook.py` for the full ML Workbench integration:

1. **Pull** account + claim data from Celonis DM via PQL
2. **Score** through both models
3. **Push** 14 columns back as Augmented Attributes on the `ACCOUNTS` table
4. **Surface** in Studio dashboards via Calculated Attributes pointing to the AAs
5. **Schedule** via Action Flow CRON (daily 6AM) → Auto-reload Data Model

### Augmented Attributes pushed

| AA Name | Type | Description |
|---|---|---|
| `ML_P2P_PROPENSITY_SCORE` | FLOAT | Payment probability (0–1) |
| `ML_P2P_RISK_TIER` | STRING | HIGH / MEDIUM / LOW / DO_NOT_CONTACT |
| `ML_P2P_EXPECTED_PAYMENT` | FLOAT | Score × self-pay balance |
| `ML_P2P_ACTION` | STRING | Recommended collection action |
| `ML_DENIAL_MAX_PROB` | FLOAT | Worst claim denial probability |
| `ML_DENIAL_AT_RISK_DOLLARS` | FLOAT | Σ(prob × billed amount) |
| `ML_DENIAL_HIGH_CLAIM_COUNT` | INTEGER | Claims above HIGH threshold |
| `ML_DENIAL_TOP_REASON` | STRING | Most common predicted denial reason |
| `ML_COMBINED_PRIORITY_SCORE` | FLOAT | Weighted blend (0–1) |
| `ML_COMBINED_PRIORITY_TIER` | STRING | HIGH / MEDIUM / LOW / MONITOR |
| `ML_UNIFIED_ACTION` | STRING | Single actionable instruction |
| `ML_SCORE_DATE` | STRING | Scoring date (YYYY-MM-DD) |

---

## Model Design Decisions

| Decision | Rationale |
|---|---|
| `HistGradientBoostingClassifier` over LightGBM | No `libomp` system dependency on macOS |
| Isotonic calibration via `IsotonicRegression` | `CalibratedClassifierCV(cv='prefit')` removed in sklearn 1.4+ |
| OOF probabilities for calibration | Prevents overfitting on training set |
| `brentq` to lock denial rate at 12% | Ensures synthetic data matches real-world payer mix |
| `KFold` (not `StratifiedKFold`) for reason model | Handles rare classes ("Not Covered", "Missing Information") |
| Module-level `FittedReasonModel` class | Pickle cannot serialize locally-defined classes |
| P2P weight 60% / Denial weight 40% | Self-pay balance is certain exposure; denial is pre-submission risk |
| Removed gender/language/zip_code from P2P | Fairness — replaced with SVI composite score |

---

## Requirements

```
scikit-learn>=1.4
optuna
shap
pandas
numpy
scipy
streamlit
plotly
joblib
```
