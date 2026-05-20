"""
1_EDA.py  —  Exploratory Data Analysis Page
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils import load_data, engineer_features

st.set_page_config(page_title="EDA | FraudGuard", page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0f172a,#1e293b);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
div[data-testid="stMetric"] {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 12px; padding: 16px 20px;
}
div[data-testid="stMetric"] label { color: #94a3b8 !important; }
div[data-testid="stMetric"] div   { color: #f1f5f9 !important; }
.insight-box {
    background: #1e293b; border-left: 3px solid #3b82f6;
    border-radius: 0 10px 10px 0; padding: 12px 16px;
    color: #94a3b8; font-size: 0.85rem; line-height: 1.6; margin-top: 8px;
}
.insight-box strong { color: #93c5fd; }
</style>""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ FraudGuard AI")
    st.markdown("---")
    st.page_link("app.py",                  label="🏠 Home")
    st.page_link("pages/1_EDA.py",          label="📊 Data Analysis")
    st.page_link("pages/2_Train_Model.py",  label="🤖 Train Model")
    st.page_link("pages/3_Predict_Claim.py",label="🔍 Predict Claim")
    st.page_link("pages/4_Results.py",      label="📈 Results & SHAP")
    st.markdown("---")
    st.markdown("**🔧 Filters**")
    sel_inc = st.selectbox("Incident Type", ["All","Single Vehicle Collision",
                            "Vehicle Theft","Multi-vehicle Collision","Parked Car"])
    sel_sev = st.selectbox("Severity",      ["All","Minor Damage","Major Damage",
                            "Total Loss","Trivial Damage"])

# ── Load ───────────────────────────────────────────────────────────────────────
try:
    df_raw = load_data()
except FileNotFoundError as e:
    st.error(str(e)); st.stop()

df = engineer_features(df_raw.copy())
df["Status"] = df["fraud_reported"].map({"Y": "Fraud", "N": "Legitimate"})

# Apply filters
dff = df.copy()
if sel_inc != "All": dff = dff[dff["incident_type"] == sel_inc]
if sel_sev != "All": dff = dff[dff["incident_severity"] == sel_sev]

# ── Header + KPIs ──────────────────────────────────────────────────────────────
st.title("📊 Exploratory Data Analysis")
st.markdown("Understand the dataset before training. All charts respond to sidebar filters.")

fraud_n = (dff["fraud_reported"] == "Y").sum()
legit_n = len(dff) - fraud_n
k1,k2,k3,k4,k5 = st.columns(5)
k1.metric("Total Claims",    f"{len(dff):,}")
k2.metric("Fraud Cases",     f"{fraud_n:,}")
k3.metric("Legitimate",      f"{legit_n:,}")
k4.metric("Fraud Rate",      f"{fraud_n/max(len(dff),1)*100:.1f}%")
k5.metric("Avg Claim (₹)",   f"{dff['total_claim_amount'].mean():,.0f}")

if fraud_n / max(legit_n,1) < 0.4:
    st.warning("⚠️ **Class Imbalance Detected** — Fraud cases are significantly fewer. SMOTE will be applied during training to fix this.")
else:
    st.success("✅ Classes are reasonably balanced.")

st.markdown("---")

# ── Row 1: Fraud Pie + Claim Box ───────────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    st.subheader("Fraud Distribution")
    counts = dff["Status"].value_counts().reset_index()
    counts.columns = ["Status","Count"]
    fig = px.pie(counts, values="Count", names="Status", hole=0.5,
                 color="Status",
                 color_discrete_map={"Fraud":"#ef4444","Legitimate":"#22c55e"})
    fig.update_traces(textposition="outside", textinfo="percent+label")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                      height=300, margin=dict(t=10,b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"""<div class="insight-box">
    <strong>Insight:</strong> {fraud_n/max(len(dff),1)*100:.1f}% of claims are fraudulent.
    Fraud cases tend to have higher claim amounts and fewer supporting documents.
    </div>""", unsafe_allow_html=True)

with c2:
    st.subheader("Claim Amount Distribution")
    fig = px.box(dff, x="Status", y="total_claim_amount", color="Status",
                 color_discrete_map={"Fraud":"#ef4444","Legitimate":"#22c55e"},
                 labels={"total_claim_amount":"Claim Amount (₹)","Status":""})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                      height=300, margin=dict(t=10,b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    fraud_avg  = dff[dff["Status"]=="Fraud"]["total_claim_amount"].mean()
    legit_avg  = dff[dff["Status"]=="Legitimate"]["total_claim_amount"].mean()
    st.markdown(f"""<div class="insight-box">
    <strong>Fraud avg:</strong> ₹{fraud_avg:,.0f} &nbsp;|&nbsp;
    <strong>Legit avg:</strong> ₹{legit_avg:,.0f}<br>
    Fraud claims are on average <strong>{fraud_avg/max(legit_avg,1):.1f}x higher</strong>.
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Row 2: Incident Type + Authorities ────────────────────────────────────────
c3, c4 = st.columns(2)

with c3:
    st.subheader("Fraud by Incident Type")
    grp = dff.groupby(["incident_type","Status"]).size().reset_index(name="Count")
    fig = px.bar(grp, x="incident_type", y="Count", color="Status", barmode="group",
                 color_discrete_map={"Fraud":"#ef4444","Legitimate":"#22c55e"},
                 labels={"incident_type":""})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                      height=300, margin=dict(t=10,b=10), xaxis_tickangle=-15)
    st.plotly_chart(fig, use_container_width=True)

with c4:
    st.subheader("Authorities Contacted — Fraud vs Legit")
    grp2 = dff.groupby(["authorities_contacted","Status"]).size().reset_index(name="Count")
    fig2 = px.bar(grp2, x="authorities_contacted", y="Count", color="Status",
                  barmode="stack",
                  color_discrete_map={"Fraud":"#ef4444","Legitimate":"#22c55e"},
                  labels={"authorities_contacted":""})
    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                       height=300, margin=dict(t=10,b=10))
    st.plotly_chart(fig2, use_container_width=True)
    none_fraud = dff[(dff["authorities_contacted"]=="None")&(dff["Status"]=="Fraud")].shape[0]
    st.markdown(f"""<div class="insight-box">
    <strong>Insight:</strong> {none_fraud} fraud cases contacted <strong>no authority at all</strong> —
    a strong red flag for the model.
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Row 3: Engineered Features ─────────────────────────────────────────────────
st.subheader("🔧 Engineered Feature Analysis")
st.markdown("These are **new features** the system creates — not present in raw data — that dramatically improve fraud detection.")

e1, e2, e3 = st.columns(3)

with e1:
    st.markdown("**Claim-to-Premium Ratio**")
    fig = px.histogram(dff, x="claim_to_premium_ratio", color="Status", nbins=40,
                       color_discrete_map={"Fraud":"#ef4444","Legitimate":"#22c55e"},
                       barmode="overlay", opacity=0.7,
                       labels={"claim_to_premium_ratio":"Ratio","Status":""})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                      height=250, margin=dict(t=5,b=5), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Fraud claims spike at very high ratios (paying little, claiming a lot)")

with e2:
    st.markdown("**No Police Report + No Witness**")
    cross = dff.groupby(["no_report_no_witness","Status"]).size().reset_index(name="Count")
    cross["Label"] = cross["no_report_no_witness"].map({0:"Has Evidence",1:"No Evidence"})
    fig = px.bar(cross, x="Label", y="Count", color="Status", barmode="group",
                 color_discrete_map={"Fraud":"#ef4444","Legitimate":"#22c55e"},
                 labels={"Label":""})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                      height=250, margin=dict(t=5,b=5), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("'No Evidence' cases are overwhelmingly fraudulent")

with e3:
    st.markdown("**Late Night Incidents (10pm–6am)**")
    night = dff.groupby(["late_night_incident","Status"]).size().reset_index(name="Count")
    night["Label"] = night["late_night_incident"].map({0:"Day Incident",1:"Night Incident"})
    fig = px.bar(night, x="Label", y="Count", color="Status", barmode="group",
                 color_discrete_map={"Fraud":"#ef4444","Legitimate":"#22c55e"},
                 labels={"Label":""})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                      height=250, margin=dict(t=5,b=5), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Night-time incidents show disproportionate fraud rate")

st.markdown("---")

# ── Correlation Heatmap ────────────────────────────────────────────────────────
st.subheader("🔥 Correlation Heatmap")
num_cols = ["age","total_claim_amount","policy_annual_premium","policy_deductable",
            "witnesses","bodily_injuries","claim_to_premium_ratio",
            "vehicle_age","high_claim_flag","no_report_no_witness",
            "late_night_incident","claim_mismatch","months_as_customer"]
num_cols = [c for c in num_cols if c in dff.columns]
corr = dff[num_cols].corr().round(2)
fig_h = px.imshow(corr, text_auto=True, aspect="auto",
                  color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
fig_h.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                    height=440, margin=dict(t=10,b=10))
st.plotly_chart(fig_h, use_container_width=True)
st.markdown("""<div class="insight-box">
<strong>Reading the heatmap:</strong> Values near +1 (dark red) mean features move together;
near -1 (dark blue) means inverse relationship.
<strong>claim_to_premium_ratio</strong> and <strong>total_claim_amount</strong>
show the strongest correlation with fraud.
</div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Raw data ───────────────────────────────────────────────────────────────────
with st.expander("📋 View Raw Data"):
    st.dataframe(dff.head(50), use_container_width=True)
    st.download_button("⬇️ Download Filtered CSV",
                       dff.to_csv(index=False), "filtered_claims.csv", "text/csv")
