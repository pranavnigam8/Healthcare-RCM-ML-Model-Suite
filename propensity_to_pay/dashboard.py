"""
dashboard.py — RCM Propensity-to-Pay Operations Dashboard
Streamlit multi-page app wired to live pipeline outputs.
Target users: Collections managers, RCM analysts, Finance leadership.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# ── Path helpers ──────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR  = os.path.join(BASE, "artifacts")
REPORTS_DIR    = os.path.join(BASE, "reports")
PLOTS_DIR      = os.path.join(REPORTS_DIR, "plots")
SCORED_DIR     = os.path.join(BASE, "data", "scored")

def _latest_scored_csv() -> str:
    files = sorted(
        [f for f in os.listdir(SCORED_DIR) if f.startswith("scored_accounts_")],
        reverse=True,
    )
    return os.path.join(SCORED_DIR, files[0]) if files else None

def _latest_monitoring_json() -> str:
    files = sorted(
        [f for f in os.listdir(SCORED_DIR) if f.startswith("model_monitoring_")],
        reverse=True,
    )
    return os.path.join(SCORED_DIR, files[0]) if files else None


# ── Data loaders (cached) ─────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_scored() -> pd.DataFrame:
    path = _latest_scored_csv()
    if not path:
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["propensity_score"] = df["propensity_score"].round(4)
    df["expected_payment_amount"] = df["expected_payment_amount"].round(2)
    return df

@st.cache_data(ttl=300)
def load_eval() -> dict:
    path = os.path.join(REPORTS_DIR, "evaluation_report.json")
    with open(path) as f:
        return json.load(f)

@st.cache_data(ttl=300)
def load_monitoring() -> dict:
    path = _latest_monitoring_json()
    if not path:
        return {}
    with open(path) as f:
        return json.load(f)

@st.cache_data(ttl=300)
def load_decile_table() -> pd.DataFrame:
    path = os.path.join(REPORTS_DIR, "decile_lift_table.csv")
    return pd.read_csv(path)

@st.cache_data(ttl=300)
def load_test_preds() -> pd.DataFrame:
    path = os.path.join(ARTIFACTS_DIR, "test_set_with_preds.csv")
    return pd.read_csv(path)


# ── Colour map ────────────────────────────────────────────────────────────────
TIER_COLORS = {
    "HIGH":           "#22c55e",
    "MEDIUM":         "#f59e0b",
    "LOW":            "#f97316",
    "DO_NOT_CONTACT": "#ef4444",
}
TIER_ORDER = ["HIGH", "MEDIUM", "LOW", "DO_NOT_CONTACT"]


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Propensity to Pay — RCM Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Main background */
    .stApp { background-color: #0f172a; color: #e2e8f0; }
    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #1e293b; }
    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px 18px;
    }
    [data-testid="metric-container"] label { color: #94a3b8 !important; font-size: 0.78rem; }
    [data-testid="metric-container"] [data-testid="stMetricValue"] { color: #f1f5f9 !important; }
    /* Headers */
    h1, h2, h3 { color: #f1f5f9 !important; }
    /* Dataframe */
    .stDataFrame { border-radius: 8px; }
    /* Divider */
    hr { border-color: #334155; }
    /* Pill badges */
    .pill {
        display: inline-block; padding: 2px 10px; border-radius: 99px;
        font-size: 0.78rem; font-weight: 600; color: #0f172a;
    }
    .pill-high   { background-color: #22c55e; }
    .pill-medium { background-color: #f59e0b; }
    .pill-low    { background-color: #f97316; }
    .pill-dnc    { background-color: #ef4444; }
    .pill-pass   { background-color: #22c55e; }
    .pill-warn   { background-color: #f59e0b; }
    .pill-fail   { background-color: #ef4444; }
    /* Section card */
    .section-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 RCM Analytics")
    st.markdown("**Propensity to Pay**")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        [
            "🏠  Executive Summary",
            "📋  Daily Worklist",
            "📊  Model Performance",
            "🔍  Feature Intelligence",
            "🔔  Monitoring & Drift",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    mon = load_monitoring()
    if mon:
        psi = mon.get("psi_overall", 0)
        psi_label = "STABLE" if psi < 0.10 else ("WARN" if psi < 0.25 else "RETRAIN")
        psi_class = "pass" if psi_label == "STABLE" else ("warn" if psi_label == "WARN" else "fail")
        st.markdown(
            f"**Model Health**  "
            f"<span class='pill pill-{psi_class}'>{psi_label}</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"PSI: {psi:.4f}  |  v{mon.get('model_version','—')}")
        st.caption(f"Last scored: {mon.get('score_date','—')}")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
if "Executive Summary" in page:
    st.markdown("# 🏠 Executive Summary")
    st.caption(f"As of {datetime.now().strftime('%B %d, %Y')}  ·  Model: {load_eval().get('model_version','—')}")

    ev  = load_eval()
    mon = load_monitoring()
    df  = load_scored()

    # ── Top KPI row ──
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accounts Scored Today",  f"{mon.get('n_accounts_scored', len(df)):,}")
    k2.metric("Expected Collections",   f"${mon.get('expected_collections_dollars', 0):,.0f}")
    k3.metric("ROC-AUC",                f"{ev.get('roc_auc', 0):.3f}")
    k4.metric("Gini Coefficient",       f"{ev.get('gini', 0):.3f}")
    k5.metric("KS Statistic",           f"{ev.get('ks_statistic', 0):.3f}")

    st.markdown("---")

    col_a, col_b = st.columns([1, 1])

    # ── Tier distribution donut ──
    with col_a:
        st.markdown("### Account Tier Distribution")
        if not df.empty:
            tier_counts = df["risk_tier"].value_counts().reindex(TIER_ORDER, fill_value=0)
            fig_donut = go.Figure(
                go.Pie(
                    labels=tier_counts.index,
                    values=tier_counts.values,
                    hole=0.55,
                    marker=dict(colors=[TIER_COLORS[t] for t in tier_counts.index]),
                    textinfo="label+percent",
                    hovertemplate="%{label}: %{value} accounts (%{percent})<extra></extra>",
                )
            )
            fig_donut.update_layout(
                paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
                font=dict(color="#e2e8f0"),
                showlegend=False,
                margin=dict(t=20, b=20, l=20, r=20),
                height=300,
            )
            fig_donut.add_annotation(
                text=f"<b>{len(df):,}</b><br>Accounts",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="#f1f5f9"),
            )
            st.plotly_chart(fig_donut, use_container_width=True)

            # Tier summary table
            tier_df = (
                df.groupby("risk_tier")
                .agg(
                    Accounts=("account_id", "count"),
                    Avg_Score=("propensity_score", "mean"),
                    Total_Balance=("self_pay_balance", "sum"),
                    Expected_Collections=("expected_payment_amount", "sum"),
                )
                .reindex(TIER_ORDER)
                .dropna(how="all")
                .reset_index()
            )
            tier_df.columns = ["Tier", "Accounts", "Avg Score", "Total Balance", "Exp. Collections"]
            tier_df["Avg Score"]           = tier_df["Avg Score"].map("{:.3f}".format)
            tier_df["Total Balance"]       = tier_df["Total Balance"].map("${:,.0f}".format)
            tier_df["Exp. Collections"]    = tier_df["Exp. Collections"].map("${:,.0f}".format)
            st.dataframe(tier_df, use_container_width=True, hide_index=True)

    # ── Top 5 actions bar chart ──
    with col_b:
        st.markdown("### Recommended Actions Today")
        if not df.empty:
            action_df = (
                df[df["risk_tier"] != "DO_NOT_CONTACT"]
                .groupby("recommended_action")
                .agg(
                    Accounts=("account_id", "count"),
                    Expected=("expected_payment_amount", "sum"),
                )
                .sort_values("Expected", ascending=True)
                .tail(8)
                .reset_index()
            )
            fig_bar = go.Figure(
                go.Bar(
                    x=action_df["Expected"],
                    y=action_df["recommended_action"],
                    orientation="h",
                    marker_color="#38bdf8",
                    text=action_df["Expected"].map("${:,.0f}".format),
                    textposition="outside",
                    hovertemplate="%{y}<br>Accounts: %{customdata}<br>Expected: $%{x:,.0f}<extra></extra>",
                    customdata=action_df["Accounts"],
                )
            )
            fig_bar.update_layout(
                paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
                font=dict(color="#e2e8f0"),
                xaxis=dict(showgrid=True, gridcolor="#334155", title="Expected Collections ($)"),
                yaxis=dict(showgrid=False),
                margin=dict(t=10, b=10, l=10, r=80),
                height=300,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Collections ROI callout
        roi = ev.get("collections_roi", {})
        st.markdown("### Top Decile ROI")
        r1, r2, r3 = st.columns(3)
        r1.metric("Top Decile Pay Rate", f"{roi.get('top_decile_collection_rate',0)*100:.1f}%",
                  f"+{(roi.get('top_decile_collection_rate',0)-roi.get('random_collection_rate',0))*100:.1f}pp vs random")
        r2.metric("Model $/Account",     f"${roi.get('roi_per_account_model',0):,.0f}")
        r3.metric("Dollar Lift (Top 10%)", f"${roi.get('dollar_lift_top_decile',0):,.0f}")

    # ── Top SHAP features ──
    st.markdown("---")
    st.markdown("### Top Predictive Features")
    top_feats = ev.get("top_features_by_shap", [])
    cols = st.columns(len(top_feats))
    for i, feat in enumerate(top_feats):
        cols[i].markdown(
            f"<div style='background:#1e293b;border:1px solid #334155;border-radius:6px;"
            f"padding:8px 12px;text-align:center;font-size:0.78rem;color:#94a3b8'>"
            f"#{i+1}<br><b style='color:#f1f5f9'>{feat.replace('_',' ').title()}</b></div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — DAILY WORKLIST
# ─────────────────────────────────────────────────────────────────────────────
elif "Daily Worklist" in page:
    st.markdown("# 📋 Daily Collections Worklist")
    st.caption("Accounts ranked by priority. Work HIGH → MEDIUM. Skip DO_NOT_CONTACT.")

    df = load_scored()
    if df.empty:
        st.warning("No scored accounts found.")
        st.stop()

    # ── Filters ──
    with st.expander("🔽  Filters", expanded=True):
        fc1, fc2, fc3, fc4 = st.columns(4)
        sel_tiers = fc1.multiselect(
            "Risk Tier",
            TIER_ORDER,
            default=["HIGH", "MEDIUM"],
        )
        sel_actions = fc2.multiselect(
            "Recommended Action",
            sorted(df["recommended_action"].unique()),
            default=[],
        )
        bal_min, bal_max = float(df["self_pay_balance"].min()), float(df["self_pay_balance"].max())
        bal_range = fc3.slider("Balance Range ($)", bal_min, bal_max, (bal_min, bal_max), step=50.0)
        sel_ar = fc4.multiselect(
            "AR Bucket",
            sorted(df["ar_bucket"].unique()),
            default=[],
        )

    # ── Apply filters ──
    mask = df["risk_tier"].isin(sel_tiers) if sel_tiers else pd.Series(True, index=df.index)
    mask &= df["self_pay_balance"].between(bal_range[0], bal_range[1])
    if sel_actions:
        mask &= df["recommended_action"].isin(sel_actions)
    if sel_ar:
        mask &= df["ar_bucket"].isin(sel_ar)

    filtered = df[mask].copy()

    # ── Summary bar ──
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Filtered Accounts",     f"{len(filtered):,}")
    s2.metric("Total Balance",         f"${filtered['self_pay_balance'].sum():,.0f}")
    s3.metric("Expected Collections",  f"${filtered['expected_payment_amount'].sum():,.0f}")
    s4.metric("Avg Propensity Score",  f"{filtered['propensity_score'].mean():.3f}" if len(filtered) else "—")

    st.markdown("---")

    # ── Display columns ──
    display_cols = [
        "priority_rank", "account_id", "patient_id", "risk_tier",
        "propensity_score", "self_pay_balance", "expected_payment_amount",
        "ar_bucket", "recommended_action",
        "top_reason_1", "top_reason_direction_1",
        "top_reason_2", "top_reason_direction_2",
        "flag_payment_plan_candidate", "flag_high_value_account",
        "portal_enrolled", "days_since_first_statement",
    ]
    display_cols = [c for c in display_cols if c in filtered.columns]

    # ── Colour-map tier column ──
    def _style_tier(val):
        color_map = {
            "HIGH": "#166534", "MEDIUM": "#78350f",
            "LOW": "#7c2d12", "DO_NOT_CONTACT": "#7f1d1d",
        }
        return f"background-color: {color_map.get(val,'#1e293b')}; color: white; font-weight: bold;"

    styled = filtered[display_cols].style.map(_style_tier, subset=["risk_tier"])

    st.dataframe(styled, use_container_width=True, hide_index=True, height=480)

    # ── Download ──
    csv_bytes = filtered[display_cols].to_csv(index=False).encode()
    st.download_button(
        "⬇️  Export Worklist (CSV)",
        data=csv_bytes,
        file_name=f"worklist_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    # ── Per-action expected collections chart ──
    st.markdown("### Expected Collections by Action (Filtered)")
    if len(filtered):
        act_summary = (
            filtered.groupby(["recommended_action", "risk_tier"])["expected_payment_amount"]
            .sum()
            .reset_index()
            .sort_values("expected_payment_amount", ascending=False)
        )
        fig_act = px.bar(
            act_summary,
            x="recommended_action",
            y="expected_payment_amount",
            color="risk_tier",
            color_discrete_map=TIER_COLORS,
            labels={"expected_payment_amount": "Expected ($)", "recommended_action": "Action"},
            category_orders={"risk_tier": TIER_ORDER},
        )
        fig_act.update_layout(
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#334155"),
            legend=dict(bgcolor="#1e293b"),
            margin=dict(t=10, b=10),
            height=320,
        )
        st.plotly_chart(fig_act, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif "Model Performance" in page:
    st.markdown("# 📊 Model Performance")

    ev = load_eval()
    decile = load_decile_table()

    # ── Scorecard ──
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    def _delta(val, target, lower_is_better=False):
        diff = val - target
        return f"{'↑' if diff >= 0 else '↓'} {abs(diff):.3f} vs target"

    m1.metric("ROC-AUC",     f"{ev['roc_auc']:.3f}",    _delta(ev['roc_auc'], 0.78))
    m2.metric("Gini",        f"{ev['gini']:.3f}",        _delta(ev['gini'], 0.56))
    m3.metric("KS",          f"{ev['ks_statistic']:.3f}",_delta(ev['ks_statistic'], 0.45))
    m4.metric("PR-AUC",      f"{ev['pr_auc']:.3f}")
    m5.metric("Brier Score", f"{ev['brier_score']:.4f}", _delta(ev['brier_score'], 0.20, lower_is_better=True))
    m6.metric("Base Rate",   f"{ev['base_rate']*100:.1f}%")

    st.markdown("---")

    # ── Plots row 1: ROC/PR + Lift ──
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("#### ROC & Precision-Recall Curves")
        roc_path = os.path.join(PLOTS_DIR, "roc_pr_curve.png")
        if os.path.exists(roc_path):
            st.image(Image.open(roc_path), use_container_width=True)
    with p2:
        st.markdown("#### Cumulative Lift Curve")
        lift_path = os.path.join(PLOTS_DIR, "lift_curve.png")
        if os.path.exists(lift_path):
            st.image(Image.open(lift_path), use_container_width=True)

    # ── Plots row 2: Calibration + Score Distribution ──
    p3, p4 = st.columns(2)
    with p3:
        st.markdown("#### Calibration Curve")
        cal_path = os.path.join(PLOTS_DIR, "calibration.png")
        if os.path.exists(cal_path):
            st.image(Image.open(cal_path), use_container_width=True)
    with p4:
        st.markdown("#### Score Distribution")
        dist_path = os.path.join(PLOTS_DIR, "score_distribution.png")
        if os.path.exists(dist_path):
            st.image(Image.open(dist_path), use_container_width=True)

    # ── Interactive Decile Lift Table ──
    st.markdown("---")
    st.markdown("### Decile Lift Table")
    st.caption("Decile 1 = highest propensity scores. Lift > 1 means the model outperforms random selection.")

    if not decile.empty:
        dec_display = decile[decile["n_accounts"] > 0].copy()
        dec_display["lift"] = dec_display["lift"].round(2)
        dec_display["cumulative_capture_rate"] = (dec_display["cumulative_capture_rate"] * 100).round(1)
        dec_display["pct_payers_in_decile"] = (dec_display["pct_payers_in_decile"] * 100).round(1)

        # Interactive bar
        fig_lift = go.Figure()
        fig_lift.add_bar(
            x=dec_display["decile"].astype(str),
            y=dec_display["lift"],
            marker_color=[
                "#22c55e" if l >= 2 else ("#f59e0b" if l >= 1 else "#ef4444")
                for l in dec_display["lift"]
            ],
            text=dec_display["lift"].map("{:.2f}x".format),
            textposition="outside",
            name="Lift",
        )
        fig_lift.add_hline(y=1.0, line_dash="dash", line_color="#64748b",
                           annotation_text="Random (1.0x)", annotation_position="top right")
        fig_lift.update_layout(
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"),
            xaxis=dict(title="Decile (1 = highest score)", showgrid=False),
            yaxis=dict(title="Lift", showgrid=True, gridcolor="#334155"),
            margin=dict(t=20, b=10),
            height=320,
            showlegend=False,
        )
        st.plotly_chart(fig_lift, use_container_width=True)

        # Table
        dec_display.columns = [c.replace("_", " ").title() for c in dec_display.columns]
        st.dataframe(dec_display, use_container_width=True, hide_index=True)

    # ── Health flags ──
    st.markdown("---")
    st.markdown("### Model Health Checks")
    for flag in ev.get("health_flags", []):
        if flag.startswith("PASS"):
            st.success(flag)
        elif flag.startswith("WARN"):
            st.warning(flag)
        else:
            st.error(flag)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — FEATURE INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────
elif "Feature Intelligence" in page:
    st.markdown("# 🔍 Feature Intelligence (SHAP)")
    st.caption(
        "SHAP (SHapley Additive exPlanations) shows how each feature drives the model's prediction. "
        "Red = pushes score up (more likely to pay). Blue = pushes score down."
    )

    imp_path    = os.path.join(PLOTS_DIR, "shap_importance.png")
    bee_path    = os.path.join(PLOTS_DIR, "shap_beeswarm.png")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Global Feature Importance")
        if os.path.exists(imp_path):
            st.image(Image.open(imp_path), use_container_width=True)
        else:
            st.info("SHAP importance plot not found. Re-run evaluate.py.")

    with c2:
        st.markdown("#### SHAP Beeswarm — Value × Direction")
        if os.path.exists(bee_path):
            st.image(Image.open(bee_path), use_container_width=True)
        else:
            st.info("SHAP beeswarm plot not found. Re-run evaluate.py.")

    # ── Feature reference table ──
    st.markdown("---")
    st.markdown("### Feature Reference — What Each Feature Means in RCM Context")
    feat_guide = pd.DataFrame([
        ("insurance_type_primary",       "Commercial > Medicare > Medicaid > Self-Pay for self-pay balance"),
        ("employment_status",            "Employed patients have stable income; strongest demographic predictor"),
        ("balance_x_bad_debt",           "Interaction: large balance + prior bad debt → very low propensity"),
        ("age",                          "Mid-40s to 60s show highest propensity; younger & very old lowest"),
        ("days_since_first_statement",   "Propensity decays fast after 60 days; sweet spot is 31-60d"),
        ("pct_balances_paid_historical", "Historical pay rate is the strongest behavioral signal"),
        ("department",                   "ED & Oncology lower; Radiology & Primary Care higher"),
        ("employed_x_portal",            "Employed + portal-enrolled = highest engagement proxy"),
        ("statement_sent_count",         "More statements without payment = lower propensity"),
        ("marital_status_Married",       "Married patients show slightly higher propensity (dual-income)"),
        ("svi_score",                    "CDC Social Vulnerability Index by census tract; replaces zip code"),
        ("prior_contact_success_rate",   "% of prior calls where contact was made; dialer effectiveness proxy"),
        ("is_tax_refund_season",         "Feb–Apr: deductible reset + tax refunds boost propensity ~3-5pp"),
        ("deductible_met_flag",          "Deductible met = patient has used insurance; engaged with system"),
        ("portal_enrolled",              "Patient portal use = digital engagement = higher self-service pay"),
    ], columns=["Feature", "RCM Interpretation"])
    st.dataframe(feat_guide, use_container_width=True, hide_index=True)

    # ── Account-level score explorer ──
    st.markdown("---")
    st.markdown("### Account Score Explorer")
    st.caption("Select an account to see what drove its propensity score.")

    df = load_scored()
    if not df.empty:
        top_accounts = df[df["risk_tier"] == "HIGH"].head(20)
        account_ids  = top_accounts["account_id"].tolist()
        sel_acct     = st.selectbox("Select Account (HIGH tier)", account_ids)
        row          = df[df["account_id"] == sel_acct].iloc[0]

        ac1, ac2, ac3, ac4 = st.columns(4)
        ac1.metric("Propensity Score",       f"{row['propensity_score']:.4f}")
        ac2.metric("Balance",                f"${row['self_pay_balance']:,.2f}")
        ac3.metric("Expected Payment",       f"${row['expected_payment_amount']:,.2f}")
        ac4.metric("Recommended Action",     row["recommended_action"])

        reason_cols = ["top_reason_1", "top_reason_direction_1",
                       "top_reason_2", "top_reason_direction_2",
                       "top_reason_3", "top_reason_direction_3"]
        reason_cols = [c for c in reason_cols if c in row.index]

        if reason_cols:
            st.markdown("**Top Score Drivers:**")
            for i in range(1, 4):
                feat = row.get(f"top_reason_{i}", "—")
                dirn = row.get(f"top_reason_direction_{i}", "")
                if feat and feat != "—":
                    icon = "🟢" if dirn == "INCREASES" else "🔴"
                    st.markdown(f"{icon} **{feat}** — {dirn} propensity to pay")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — MONITORING & DRIFT
# ─────────────────────────────────────────────────────────────────────────────
elif "Monitoring" in page:
    st.markdown("# 🔔 Monitoring & Drift")
    st.caption(
        "PSI < 0.10 = stable. 0.10–0.25 = investigate. > 0.25 = retrain required. "
        "Feature drift alerts fire when individual feature distributions shift significantly."
    )

    mon = load_monitoring()
    ev  = load_eval()

    if not mon:
        st.warning("No monitoring data found.")
        st.stop()

    # ── PSI gauge ──
    psi = mon.get("psi_overall", 0)
    psi_color = "#22c55e" if psi < 0.10 else ("#f59e0b" if psi < 0.25 else "#ef4444")
    psi_label = "STABLE" if psi < 0.10 else ("INVESTIGATE" if psi < 0.25 else "RETRAIN NOW")

    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=psi,
            number=dict(font=dict(color="#f1f5f9", size=36)),
            delta=dict(reference=0.10, increasing=dict(color="#ef4444"), decreasing=dict(color="#22c55e")),
            gauge=dict(
                axis=dict(range=[0, 0.35], tickcolor="#94a3b8", tickfont=dict(color="#94a3b8")),
                bar=dict(color=psi_color),
                bgcolor="#0f172a",
                borderwidth=1,
                bordercolor="#334155",
                steps=[
                    dict(range=[0.00, 0.10], color="#064e3b"),
                    dict(range=[0.10, 0.25], color="#78350f"),
                    dict(range=[0.25, 0.35], color="#7f1d1d"),
                ],
                threshold=dict(line=dict(color="#ef4444", width=3), thickness=0.8, value=0.25),
            ),
            title=dict(text=f"Population Stability Index (PSI)<br><b>{psi_label}</b>",
                       font=dict(color="#94a3b8", size=14)),
        )
    )
    fig_gauge.update_layout(
        paper_bgcolor="#1e293b",
        font=dict(color="#e2e8f0"),
        height=280,
        margin=dict(t=30, b=10, l=30, r=30),
    )

    g_col, d_col = st.columns([1, 2])
    with g_col:
        st.plotly_chart(fig_gauge, use_container_width=True)

    with d_col:
        st.markdown("### Score Distribution Percentiles (Today)")
        pctls = mon.get("score_distribution_percentiles", {})
        pct_df = pd.DataFrame([
            {"Percentile": "P10", "Score": pctls.get("p10", 0)},
            {"Percentile": "P25", "Score": pctls.get("p25", 0)},
            {"Percentile": "P50 (Median)", "Score": pctls.get("p50", 0)},
            {"Percentile": "P75", "Score": pctls.get("p75", 0)},
            {"Percentile": "P90", "Score": pctls.get("p90", 0)},
        ])
        fig_pct = go.Figure(
            go.Bar(
                x=pct_df["Score"],
                y=pct_df["Percentile"],
                orientation="h",
                marker_color="#38bdf8",
                text=pct_df["Score"].map("{:.4f}".format),
                textposition="outside",
            )
        )
        fig_pct.update_layout(
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"),
            xaxis=dict(range=[0, 0.60], showgrid=True, gridcolor="#334155"),
            yaxis=dict(showgrid=False),
            margin=dict(t=10, b=10, l=10, r=60),
            height=220,
        )
        st.plotly_chart(fig_pct, use_container_width=True)

    # ── Today's scored batch summary ──
    st.markdown("---")
    st.markdown("### Today's Scoring Batch")
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("HIGH Tier",    f"{mon.get('pct_high_tier',0)*100:.1f}%")
    b2.metric("MEDIUM Tier",  f"{mon.get('pct_medium_tier',0)*100:.1f}%")
    b3.metric("LOW Tier",     f"{mon.get('pct_low_tier',0)*100:.1f}%")
    b4.metric("DNC Tier",     f"{mon.get('pct_dnc_tier',0)*100:.1f}%")
    b5.metric("Mean Score",   f"{mon.get('mean_propensity_score',0):.4f}")

    # ── Drift alerts ──
    st.markdown("---")
    st.markdown("### Feature Drift Alerts")
    alerts = mon.get("feature_drift_alerts", [])
    if not alerts:
        st.success("✅  No feature drift detected. All input distributions are stable.")
    else:
        for alert in alerts:
            st.warning(f"⚠️  {alert}")

    # ── Retrain thresholds reference ──
    st.markdown("---")
    st.markdown("### Monitoring Thresholds Reference")
    thresh_df = pd.DataFrame([
        ("PSI < 0.10",  "STABLE",    "No action required"),
        ("PSI 0.10-0.25","INVESTIGATE","Review feature drift; consider retraining"),
        ("PSI > 0.25",  "RETRAIN",   "Trigger immediate retraining pipeline"),
        ("ROC-AUC < 0.70","DEGRADE",  "Model performance below minimum threshold"),
        ("KS < 0.35",   "DEGRADE",   "Separation below operational threshold"),
        ("Brier > 0.20","CALIBRATION","Recalibrate model probability outputs"),
    ], columns=["Condition", "Status", "Action"])
    st.dataframe(thresh_df, use_container_width=True, hide_index=True)

    # ── Recommended cadence ──
    st.info(
        "**Recommended refresh cadence:** Score daily (overnight batch). "
        "Retrain monthly or when PSI > 0.25. "
        "Feature engineering refresh on payer contract changes and Jan 1 (deductible reset)."
    )
