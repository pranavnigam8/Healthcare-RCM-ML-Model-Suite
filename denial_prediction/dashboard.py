"""
dashboard.py — Denial Prediction Pre-Submission Operations Dashboard
Target users: Billers, coders, auth coordinators, RCM directors.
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

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS   = os.path.join(BASE, "artifacts")
REPORTS     = os.path.join(BASE, "reports")
PLOTS       = os.path.join(REPORTS, "plots")
SCORED_DIR  = os.path.join(BASE, "data", "scored")


def _latest(prefix: str, ext: str) -> str | None:
    if not os.path.exists(SCORED_DIR):
        return None
    files = sorted([f for f in os.listdir(SCORED_DIR) if f.startswith(prefix) and f.endswith(ext)], reverse=True)
    return os.path.join(SCORED_DIR, files[0]) if files else None


# ── Loaders ────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_scored() -> pd.DataFrame:
    path = _latest("scored_claims_", ".csv")
    return pd.read_csv(path) if path else pd.DataFrame()

@st.cache_data(ttl=300)
def load_eval() -> dict:
    p = os.path.join(REPORTS, "evaluation_report.json")
    return json.load(open(p)) if os.path.exists(p) else {}

@st.cache_data(ttl=300)
def load_monitoring() -> dict:
    p = _latest("model_monitoring_", ".json")
    return json.load(open(p)) if p else {}

@st.cache_data(ttl=300)
def load_decile() -> pd.DataFrame:
    p = os.path.join(REPORTS, "decile_lift_table.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


# ── Colours ────────────────────────────────────────────────────────────────────
TIER_COLORS = {
    "HIGH":   "#ef4444",   # Red  — STOP, fix before submit
    "MEDIUM": "#f59e0b",   # Amber — submit with caution
    "LOW":    "#38bdf8",   # Blue  — submit, low risk
    "CLEAR":  "#22c55e",   # Green — clear to submit
}
TIER_ORDER = ["HIGH", "MEDIUM", "LOW", "CLEAR"]

REASON_COLORS = {
    "Authorization":       "#ef4444",
    "Eligibility":         "#f97316",
    "Coding Error":        "#f59e0b",
    "Medical Necessity":   "#a78bfa",
    "Timely Filing":       "#fb7185",
    "Duplicate":           "#94a3b8",
    "Missing Information": "#34d399",
    "Not Covered":         "#64748b",
}

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Denial Prediction — RCM Dashboard",
    page_icon="🚫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background-color: #0f172a; color: #e2e8f0; }
[data-testid="stSidebar"] { background-color: #1e293b; }
[data-testid="metric-container"] {
    background-color: #1e293b; border: 1px solid #334155;
    border-radius: 8px; padding: 14px 18px;
}
[data-testid="metric-container"] label { color: #94a3b8 !important; font-size: 0.78rem; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #f1f5f9 !important; }
h1, h2, h3 { color: #f1f5f9 !important; }
hr { border-color: #334155; }
.pill { display:inline-block; padding:2px 10px; border-radius:99px;
        font-size:0.78rem; font-weight:600; color:#0f172a; }
.pill-high   { background:#ef4444; }
.pill-medium { background:#f59e0b; }
.pill-low    { background:#38bdf8; }
.pill-clear  { background:#22c55e; }
.pill-pass   { background:#22c55e; }
.pill-warn   { background:#f59e0b; }
.pill-fail   { background:#ef4444; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚫 Denial Prevention")
    st.markdown("**Pre-Submission RCM**")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠  Executive Summary",
        "📋  Pre-Submission Worklist",
        "📊  Model Performance",
        "🔍  Feature Intelligence",
        "🔔  Monitoring & Drift",
    ], label_visibility="collapsed")
    st.markdown("---")

    mon = load_monitoring()
    if mon:
        psi = mon.get("psi_overall", 0)
        psi_cls = "pass" if psi < 0.10 else ("warn" if psi < 0.25 else "fail")
        psi_lbl = "STABLE" if psi < 0.10 else ("WARN" if psi < 0.25 else "RETRAIN")
        st.markdown(
            f"**Model Health**  <span class='pill pill-{psi_cls}'>{psi_lbl}</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"PSI: {psi:.4f}  |  v{mon.get('model_version','—')}")
        st.caption(f"Last scored: {mon.get('score_date','—')}")
        urgent = mon.get("urgent_claims", 0)
        if urgent:
            st.error(f"⚠️ {urgent} URGENT claims need immediate action")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
if "Executive Summary" in page:
    st.markdown("# 🏠 Executive Summary")
    st.caption(f"Pre-submission denial risk  ·  {datetime.now().strftime('%B %d, %Y')}  ·  Model: {load_eval().get('model_version','—')}")

    ev  = load_eval()
    mon = load_monitoring()
    df  = load_scored()

    # ── KPIs ──────────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Claims Scored Today",   f"{mon.get('n_claims_scored', len(df)):,}")
    k2.metric("URGENT — Act Now",      f"{mon.get('urgent_claims', 0):,}")
    k3.metric("ROC-AUC",               f"{ev.get('roc_auc', 0):.3f}")
    k4.metric("Gini",                  f"{ev.get('gini', 0):.3f}")
    k5.metric("Top Decile Lift",       f"{ev.get('top_decile_lift', 0):.2f}x")

    st.markdown("---")

    col_a, col_b = st.columns([1, 1])

    # ── Tier donut ────────────────────────────────────────────────────────────
    with col_a:
        st.markdown("### Claim Risk Distribution")
        if not df.empty:
            tier_counts = df["denial_risk_tier"].value_counts().reindex(TIER_ORDER, fill_value=0)
            fig = go.Figure(go.Pie(
                labels=tier_counts.index,
                values=tier_counts.values,
                hole=0.55,
                marker=dict(colors=[TIER_COLORS[t] for t in tier_counts.index]),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value} claims (%{percent})<extra></extra>",
            ))
            fig.add_annotation(
                text=f"<b>{len(df):,}</b><br>Claims",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="#f1f5f9"),
            )
            fig.update_layout(
                paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
                font=dict(color="#e2e8f0"), showlegend=False,
                margin=dict(t=20,b=20,l=20,r=20), height=280,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Tier summary table
            tier_df = (
                df.groupby("denial_risk_tier")
                .agg(Claims=("claim_id","count"), Avg_Risk=("denial_probability","mean"),
                     Total_Billed=("billed_amount","sum"))
                .reindex(TIER_ORDER).dropna(how="all").reset_index()
            )
            tier_df.columns = ["Tier","Claims","Avg Risk Score","Total Billed"]
            tier_df["Avg Risk Score"] = tier_df["Avg Risk Score"].map("{:.3f}".format)
            tier_df["Total Billed"]   = tier_df["Total Billed"].map("${:,.0f}".format)
            st.dataframe(tier_df, use_container_width=True, hide_index=True)

    # ── Top predicted reasons ─────────────────────────────────────────────────
    with col_b:
        st.markdown("### Predicted Denial Reasons (Today's Batch)")
        reasons = mon.get("top_predicted_reasons", {})
        if reasons:
            reason_df = pd.DataFrame(list(reasons.items()), columns=["Reason", "Pct"])
            reason_df = reason_df.sort_values("Pct", ascending=True)
            reason_df["Pct_pct"] = (reason_df["Pct"] * 100).round(1)

            fig_r = go.Figure(go.Bar(
                x=reason_df["Pct_pct"],
                y=reason_df["Reason"],
                orientation="h",
                marker_color=[REASON_COLORS.get(r, "#94a3b8") for r in reason_df["Reason"]],
                text=reason_df["Pct_pct"].map("{:.1f}%".format),
                textposition="outside",
            ))
            fig_r.update_layout(
                paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
                font=dict(color="#e2e8f0"),
                xaxis=dict(title="% of Predicted Denials", showgrid=True, gridcolor="#334155"),
                yaxis=dict(showgrid=False),
                margin=dict(t=10,b=10,l=10,r=60),
                height=300,
            )
            st.plotly_chart(fig_r, use_container_width=True)

        # ROI callout
        savings = ev.get("estimated_rework_savings_top_decile", 0)
        st.markdown("### Revenue Impact")
        r1, r2, r3 = st.columns(3)
        r1.metric("Est. Rework Savings",       f"${savings:,}", "Top decile only")
        r2.metric("Cost per Rework",           "$25",  "Industry avg (MGMA)")
        r3.metric("Base Denial Rate",          f"{ev.get('base_denial_rate',0)*100:.1f}%")

    # ── Top SHAP features ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Top Predictive Features")
    top_feats = ev.get("top_features_by_shap", [])
    if top_feats:
        cols = st.columns(min(len(top_feats), 10))
        for i, feat in enumerate(top_feats[:10]):
            cols[i].markdown(
                f"<div style='background:#1e293b;border:1px solid #334155;border-radius:6px;"
                f"padding:8px 12px;text-align:center;font-size:0.78rem;color:#94a3b8'>"
                f"#{i+1}<br><b style='color:#f1f5f9'>{feat.replace('_',' ').title()}</b></div>",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — PRE-SUBMISSION WORKLIST
# ─────────────────────────────────────────────────────────────────────────────
elif "Worklist" in page:
    st.markdown("# 📋 Pre-Submission Claim Worklist")
    st.caption("Work HIGH (red) first. Hold claims with HOLD actions — do not submit until resolved.")

    df = load_scored()
    if df.empty:
        st.warning("No scored claims found. Run main.py first.")
        st.stop()

    # ── URGENT banner ─────────────────────────────────────────────────────────
    urgent = df[df.get("flag_urgent", pd.Series(0, index=df.index)) == 1]
    if len(urgent):
        st.error(f"🚨 {len(urgent)} URGENT claims — timely filing risk or duplicate detected")

    # ── Filters ───────────────────────────────────────────────────────────────
    with st.expander("🔽  Filters", expanded=True):
        fc1, fc2, fc3, fc4 = st.columns(4)
        sel_tiers = fc1.multiselect("Risk Tier", TIER_ORDER, default=["HIGH", "MEDIUM"])
        sel_payer = fc2.multiselect("Payer", sorted(df["payer_name"].unique()) if "payer_name" in df.columns else [], default=[])
        sel_spec  = fc3.multiselect("Specialty", sorted(df["specialty"].unique()) if "specialty" in df.columns else [], default=[])
        sel_action = fc4.multiselect("Action Type",
            [a for a in df["recommended_action"].unique() if "HOLD" in a or "URGENT" in a or "REVIEW" in a],
            default=[])

    mask = df["denial_risk_tier"].isin(sel_tiers) if sel_tiers else pd.Series(True, index=df.index)
    if sel_payer:  mask &= df["payer_name"].isin(sel_payer)
    if sel_spec:   mask &= df["specialty"].isin(sel_spec)
    if sel_action: mask &= df["recommended_action"].isin(sel_action)
    filtered = df[mask].copy()

    # ── Summary ───────────────────────────────────────────────────────────────
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Filtered Claims",       f"{len(filtered):,}")
    s2.metric("Total Billed",          f"${filtered['billed_amount'].sum():,.0f}" if "billed_amount" in filtered.columns else "—")
    s3.metric("Avg Risk Score",        f"{filtered['denial_probability'].mean():.3f}" if len(filtered) else "—")
    s4.metric("HOLD Actions",          f"{(filtered['recommended_action'].str.startswith('HOLD')).sum():,}" if len(filtered) else "—")

    st.markdown("---")

    # ── Styled table ──────────────────────────────────────────────────────────
    display_cols = [c for c in [
        "priority_rank", "claim_id", "patient_id", "payer_name", "specialty",
        "cpt_category", "billed_amount", "denial_risk_tier", "denial_probability",
        "recommended_action", "top_denial_reason_1", "top_denial_prob_1",
        "top_denial_reason_2", "auth_required", "auth_obtained",
        "timely_filing_risk", "duplicate_claim_flag", "days_since_service",
    ] if c in filtered.columns]

    def _style_tier(val):
        bg = {"HIGH":"#7f1d1d","MEDIUM":"#78350f","LOW":"#1e3a5f","CLEAR":"#14532d"}.get(val,"#1e293b")
        return f"background-color:{bg}; color:white; font-weight:bold;"

    styled = filtered[display_cols].style.map(_style_tier, subset=["denial_risk_tier"])
    st.dataframe(styled, use_container_width=True, hide_index=True, height=460)

    st.download_button(
        "⬇️  Export Worklist (CSV)",
        data=filtered[display_cols].to_csv(index=False).encode(),
        file_name=f"denial_worklist_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    # ── Action breakdown ──────────────────────────────────────────────────────
    st.markdown("### Action Queue Breakdown")
    if len(filtered):
        act = filtered.groupby("recommended_action").agg(
            Claims=("claim_id","count"),
            Total_Billed=("billed_amount","sum") if "billed_amount" in filtered.columns else ("claim_id","count"),
        ).sort_values("Claims", ascending=False).reset_index()

        fig_act = px.bar(
            act, x="Claims", y="recommended_action", orientation="h",
            color="recommended_action",
            color_discrete_sequence=["#ef4444","#f59e0b","#38bdf8","#22c55e","#a78bfa","#94a3b8","#64748b"],
            labels={"recommended_action":"Action","Claims":"# Claims"},
        )
        fig_act.update_layout(
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"), showlegend=False,
            xaxis=dict(showgrid=True, gridcolor="#334155"),
            yaxis=dict(showgrid=False),
            margin=dict(t=10,b=10), height=320,
        )
        st.plotly_chart(fig_act, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif "Model Performance" in page:
    st.markdown("# 📊 Model Performance")

    ev     = load_eval()
    decile = load_decile()

    m1,m2,m3,m4,m5,m6 = st.columns(6)
    m1.metric("ROC-AUC",     f"{ev.get('roc_auc',0):.3f}")
    m2.metric("Gini",        f"{ev.get('gini',0):.3f}")
    m3.metric("KS",          f"{ev.get('ks_statistic',0):.3f}")
    m4.metric("PR-AUC",      f"{ev.get('pr_auc',0):.3f}")
    m5.metric("Brier Score", f"{ev.get('brier_score',0):.4f}")
    m6.metric("Base Denial Rate", f"{ev.get('base_denial_rate',0)*100:.1f}%")

    st.markdown("---")

    p1,p2 = st.columns(2)
    with p1:
        st.markdown("#### ROC & PR Curves")
        rp = os.path.join(PLOTS, "roc_pr_curve.png")
        if os.path.exists(rp): st.image(Image.open(rp), use_container_width=True)

    with p2:
        st.markdown("#### Score Distribution")
        dp = os.path.join(PLOTS, "score_distribution.png")
        if os.path.exists(dp): st.image(Image.open(dp), use_container_width=True)

    p3,p4 = st.columns(2)
    with p3:
        st.markdown("#### Calibration Curve")
        cp = os.path.join(PLOTS, "calibration.png")
        if os.path.exists(cp): st.image(Image.open(cp), use_container_width=True)

    with p4:
        st.markdown("#### Denial Reason Distribution (Test Set)")
        reasons = ev.get("denial_reason_dist", {})
        if reasons:
            rd = pd.DataFrame(list(reasons.items()), columns=["Reason","Share"]).sort_values("Share", ascending=True)
            fig = go.Figure(go.Bar(
                x=(rd["Share"]*100).round(1), y=rd["Reason"], orientation="h",
                marker_color=[REASON_COLORS.get(r,"#94a3b8") for r in rd["Reason"]],
                text=(rd["Share"]*100).round(1).map("{:.1f}%".format), textposition="outside",
            ))
            fig.update_layout(
                paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
                font=dict(color="#e2e8f0"),
                xaxis=dict(title="% of Denials", showgrid=True, gridcolor="#334155"),
                yaxis=dict(showgrid=False),
                margin=dict(t=10,b=10,l=10,r=60), height=280,
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Decile lift ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Decile Lift — Denial Capture")
    st.caption("Decile 1 = highest denial probability scores. Lift > 1 = model finds denials better than random.")

    if not decile.empty:
        fig_lift = go.Figure(go.Bar(
            x=decile["decile"].astype(str),
            y=decile["lift"],
            marker_color=["#ef4444" if l >= 2 else ("#f59e0b" if l >= 1 else "#22c55e") for l in decile["lift"]],
            text=decile["lift"].map("{:.2f}x".format), textposition="outside",
        ))
        fig_lift.add_hline(y=1.0, line_dash="dash", line_color="#64748b",
                           annotation_text="Random (1.0x)", annotation_position="top right")
        fig_lift.update_layout(
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"),
            xaxis=dict(title="Score Decile (1=highest)", showgrid=False),
            yaxis=dict(title="Lift", showgrid=True, gridcolor="#334155"),
            margin=dict(t=20,b=10), height=300, showlegend=False,
        )
        st.plotly_chart(fig_lift, use_container_width=True)
        st.dataframe(decile, use_container_width=True, hide_index=True)

    for flag in ev.get("health_flags", []):
        if "PASS" in flag:   st.success(flag)
        elif "WARN" in flag: st.warning(flag)
        else:                st.error(flag)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — FEATURE INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────
elif "Feature Intelligence" in page:
    st.markdown("# 🔍 Feature Intelligence (SHAP)")
    st.caption("SHAP shows what drives denial probability for each claim. Red = higher denial risk. Blue = lower risk.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Global Feature Importance")
        ip = os.path.join(PLOTS, "shap_importance.png")
        if os.path.exists(ip): st.image(Image.open(ip), use_container_width=True)
        else: st.info("Run evaluate.py with SHAP installed.")

    with c2:
        st.markdown("#### SHAP Beeswarm")
        bp = os.path.join(PLOTS, "shap_beeswarm.png")
        if os.path.exists(bp): st.image(Image.open(bp), use_container_width=True)
        else: st.info("Run evaluate.py with SHAP installed.")

    # ── RCM feature guide ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Feature Reference — RCM Interpretation")
    guide = pd.DataFrame([
        ("auth_gap",                    "auth_required=1 AND auth_obtained=0 — most powerful single predictor"),
        ("auth_required",               "CPT-payer combination historically requires prior auth"),
        ("auth_expired",                "Auth obtained but expiry date passed before service"),
        ("coverage_active",             "Eligibility check (271) confirms plan is active on DOS"),
        ("eligibility_verified",        "Whether a 270/271 eligibility check was run pre-service"),
        ("duplicate_claim_flag",        "Clearinghouse or claim system flagged as potential duplicate"),
        ("timely_filing_risk",          "Days since service > 75d — most payers have 90-day filing limit"),
        ("cpt_payer_denial_rate",       "Historical 835 denial rate for this exact CPT x payer combination"),
        ("payer_historical_denial_rate","This payer's overall claim denial rate over past 12 months"),
        ("invalid_modifier_combination","Modifier combination fails NCCI (National Correct Coding Initiative) edits"),
        ("provider_in_network",         "Out-of-network claims have higher denial rates and require balance billing rules"),
        ("days_since_service",          "Aging claim → timely filing risk and documentation loss"),
        ("billed_amount_log",           "High-dollar claims receive more payer scrutiny"),
        ("auth_dx_mismatch",            "ICD-10 on claim doesn't match ICD-10 on auth approval"),
        ("new_provider_payer_relationship", "Provider hasn't billed this payer before — credentialing lag risk"),
    ], columns=["Feature", "RCM Interpretation"])
    st.dataframe(guide, use_container_width=True, hide_index=True)

    # ── Claim explorer ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Claim Risk Explorer — Why is this claim high risk?")
    df = load_scored()
    if not df.empty:
        high_claims = df[df["denial_risk_tier"] == "HIGH"]["claim_id"].head(30).tolist()
        sel = st.selectbox("Select HIGH-risk claim", high_claims)
        row = df[df["claim_id"] == sel].iloc[0]

        a1,a2,a3,a4 = st.columns(4)
        a1.metric("Denial Probability",  f"{row['denial_probability']:.4f}")
        a2.metric("Billed Amount",        f"${row.get('billed_amount',0):,.2f}")
        a3.metric("Payer",                row.get("payer_name","—"))
        a4.metric("Recommended Action",   row["recommended_action"][:40] + "…" if len(row["recommended_action"]) > 40 else row["recommended_action"])

        st.markdown("**Top Predicted Denial Reasons:**")
        for i in range(1, 4):
            r = row.get(f"top_denial_reason_{i}", "—")
            p = row.get(f"top_denial_prob_{i}", 0)
            if r and r != "—":
                col = REASON_COLORS.get(r, "#94a3b8")
                st.markdown(
                    f"<span style='color:{col}; font-weight:bold'>{r}</span>  —  {p*100:.1f}% probability",
                    unsafe_allow_html=True,
                )

        st.markdown("**Key Risk Flags:**")
        flags_map = {
            "auth_required":               ("Prior auth required for this CPT/payer", True),
            "auth_obtained":               ("Auth obtained", False),
            "timely_filing_risk":          ("Timely filing risk (>75 days)", True),
            "duplicate_claim_flag":        ("Duplicate claim detected", True),
            "coverage_active":             ("Coverage active", False),
            "eligibility_verified":        ("Eligibility verified", False),
            "invalid_modifier_combination":("Invalid modifier combination", True),
        }
        for col_name, (label, is_bad_when_true) in flags_map.items():
            if col_name in row.index:
                val = bool(row[col_name])
                if val and is_bad_when_true:
                    st.markdown(f"🔴 **{label}** — YES (risk factor)")
                elif val and not is_bad_when_true:
                    st.markdown(f"🟢 **{label}** — YES (positive)")
                elif not val and is_bad_when_true:
                    st.markdown(f"🟢 **{label}** — NO (positive)")
                else:
                    st.markdown(f"🔴 **{label}** — NO (risk factor)")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — MONITORING & DRIFT
# ─────────────────────────────────────────────────────────────────────────────
elif "Monitoring" in page:
    st.markdown("# 🔔 Monitoring & Drift")
    mon = load_monitoring()
    ev  = load_eval()

    if not mon:
        st.warning("No monitoring data. Run main.py first.")
        st.stop()

    psi = mon.get("psi_overall", 0)
    psi_color = "#22c55e" if psi < 0.10 else ("#f59e0b" if psi < 0.25 else "#ef4444")
    psi_label = "STABLE" if psi < 0.10 else ("INVESTIGATE" if psi < 0.25 else "RETRAIN NOW")

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=psi,
        number=dict(font=dict(color="#f1f5f9",size=36)),
        delta=dict(reference=0.10, increasing=dict(color="#ef4444"), decreasing=dict(color="#22c55e")),
        gauge=dict(
            axis=dict(range=[0,0.35], tickcolor="#94a3b8", tickfont=dict(color="#94a3b8")),
            bar=dict(color=psi_color),
            bgcolor="#0f172a", borderwidth=1, bordercolor="#334155",
            steps=[
                dict(range=[0.00,0.10],color="#064e3b"),
                dict(range=[0.10,0.25],color="#78350f"),
                dict(range=[0.25,0.35],color="#7f1d1d"),
            ],
            threshold=dict(line=dict(color="#ef4444",width=3), thickness=0.8, value=0.25),
        ),
        title=dict(text=f"Population Stability Index<br><b>{psi_label}</b>", font=dict(color="#94a3b8",size=14)),
    ))
    fig_gauge.update_layout(
        paper_bgcolor="#1e293b", font=dict(color="#e2e8f0"),
        height=260, margin=dict(t=30,b=10,l=30,r=30),
    )

    g_col, d_col = st.columns([1, 2])
    with g_col:
        st.plotly_chart(fig_gauge, use_container_width=True)

    with d_col:
        st.markdown("### Today's Batch Summary")
        b1,b2,b3,b4,b5 = st.columns(5)
        b1.metric("HIGH Tier",    f"{mon.get('pct_high_tier',0)*100:.1f}%")
        b2.metric("MEDIUM Tier",  f"{mon.get('pct_medium_tier',0)*100:.1f}%")
        b3.metric("LOW Tier",     f"{mon.get('pct_low_tier',0)*100:.1f}%")
        b4.metric("CLEAR Tier",   f"{mon.get('pct_clear_tier',0)*100:.1f}%")
        b5.metric("Urgent",       f"{mon.get('urgent_claims',0):,}")

        pctls = mon.get("score_distribution_percentiles", {})
        pct_df = pd.DataFrame([
            {"Percentile":"P10","Score":pctls.get("p10",0)},
            {"Percentile":"P25","Score":pctls.get("p25",0)},
            {"Percentile":"P50","Score":pctls.get("p50",0)},
            {"Percentile":"P75","Score":pctls.get("p75",0)},
            {"Percentile":"P90","Score":pctls.get("p90",0)},
        ])
        fig_p = go.Figure(go.Bar(
            x=pct_df["Score"], y=pct_df["Percentile"], orientation="h",
            marker_color="#38bdf8", text=pct_df["Score"].map("{:.4f}".format), textposition="outside",
        ))
        fig_p.update_layout(
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"),
            xaxis=dict(range=[0,0.70], showgrid=True, gridcolor="#334155"),
            yaxis=dict(showgrid=False),
            margin=dict(t=10,b=10,l=10,r=60), height=200,
        )
        st.plotly_chart(fig_p, use_container_width=True)

    st.markdown("---")
    alerts = mon.get("drift_alerts", [])
    if not alerts:
        st.success("✅ No drift detected. Input distributions are stable.")
    else:
        for a in alerts: st.warning(f"⚠️ {a}")

    st.markdown("---")
    st.markdown("### Monitoring Thresholds")
    thresh_df = pd.DataFrame([
        ("PSI < 0.10",   "STABLE",      "No action required"),
        ("PSI 0.10-0.25","INVESTIGATE", "Review feature distributions, check upstream data"),
        ("PSI > 0.25",   "RETRAIN",     "Trigger retraining pipeline immediately"),
        ("AUC < 0.75",   "DEGRADE",     "Model performance below minimum — do not use for decisions"),
    ], columns=["Condition","Status","Action"])
    st.dataframe(thresh_df, use_container_width=True, hide_index=True)

    st.info(
        "**Refresh cadence:** Score claims nightly (batch) or in real-time via API at claim creation. "
        "Retrain monthly or on payer contract changes. "
        "Key seasonal event: Jan 1 deductible reset changes auth patterns significantly."
    )
