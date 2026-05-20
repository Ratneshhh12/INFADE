"""
3_Predict_Claim.py  —  Live Claim Prediction Page
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
from utils import predict_claim, model_exists, get_feature_label

st.set_page_config(page_title="Predict | FraudGuard", page_icon="🔍", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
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

.fraud-banner {
    background: linear-gradient(135deg,#450a0a,#7f1d1d);
    border: 2px solid #ef4444;
    border-radius: 18px; padding: 30px 36px; text-align: center;
}
.legit-banner {
    background: linear-gradient(135deg,#052e16,#14532d);
    border: 2px solid #22c55e;
    border-radius: 18px; padding: 30px 36px; text-align: center;
}
.verdict-label { font-size: 1rem; font-weight: 600; letter-spacing: 0.08em;
                 text-transform: uppercase; margin-bottom: 6px; }
.verdict-main  { font-size: 2.2rem; font-weight: 800; margin: 0; }
.verdict-prob  { font-size: 3rem; font-weight: 800; margin: 8px 0 2px; }
.verdict-sub   { font-size: 0.88rem; opacity: 0.8; }

.reason-card {
    background: #1e293b; border-radius: 12px;
    padding: 14px 18px; margin-bottom: 10px;
    border-left: 4px solid #f59e0b;
    display: flex; align-items: center; gap: 14px;
}
.reason-card.up   { border-left-color: #ef4444; }
.reason-card.down { border-left-color: #22c55e; }
.reason-icon { font-size: 1.3rem; flex-shrink: 0; }
.reason-text strong { color: #e2e8f0; font-size: 0.9rem; display: block; }
.reason-text span   { color: #64748b; font-size: 0.78rem; }

.flag-box {
    background: #1e293b; border: 1px solid #334155; border-radius: 12px;
    padding: 16px 20px; margin-bottom: 10px;
}
.flag-box h5 { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase;
               letter-spacing: 0.05em; margin: 0 0 6px; }
.flag-box p  { color: #f1f5f9; font-size: 0.95rem; font-weight: 500; margin: 0; }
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
    st.markdown("**🧪 Test Scenarios**")
    scenario = st.selectbox("Load example", [
        "— Custom Input —",
        "🚨 High-Risk Fraud",
        "✅ Clear Legitimate",
        "⚠️ Borderline Case",
    ])

# Scenario presets
SCENARIOS = {
    "🚨 High-Risk Fraud": dict(
        age=38, months_as_customer=4, policy_deductable=500,
        policy_annual_premium=750.0, umbrella_limit=0,
        capital_gains=0, capital_loss=0,
        insured_education_level="High School", insured_occupation="sales",
        insured_hobbies="skydiving", insured_relationship="not-in-family",
        incident_type="Single Vehicle Collision", collision_type="Front Collision",
        incident_severity="Total Loss", authorities_contacted="None",
        incident_hour_of_the_day=3, number_of_vehicles_involved=1,
        property_damage="YES", bodily_injuries=2,
        witnesses=0, police_report_available="NO",
        total_claim_amount=72000, injury_claim=18000,
        property_claim=12000, vehicle_claim=42000,
        auto_make="BMW", auto_year=2005,
    ),
    "✅ Clear Legitimate": dict(
        age=52, months_as_customer=96, policy_deductable=2000,
        policy_annual_premium=2200.0, umbrella_limit=2000000,
        capital_gains=75000, capital_loss=0,
        insured_education_level="Masters", insured_occupation="exec-managerial",
        insured_hobbies="golf", insured_relationship="husband",
        incident_type="Multi-vehicle Collision", collision_type="Rear Collision",
        incident_severity="Minor Damage", authorities_contacted="Police",
        incident_hour_of_the_day=14, number_of_vehicles_involved=2,
        property_damage="NO", bodily_injuries=0,
        witnesses=3, police_report_available="YES",
        total_claim_amount=3200, injury_claim=0,
        property_claim=3200, vehicle_claim=0,
        auto_make="Honda", auto_year=2020,
    ),
    "⚠️ Borderline Case": dict(
        age=44, months_as_customer=24, policy_deductable=1000,
        policy_annual_premium=1400.0, umbrella_limit=1000000,
        capital_gains=25000, capital_loss=0,
        insured_education_level="College", insured_occupation="craft-repair",
        insured_hobbies="camping", insured_relationship="wife",
        incident_type="Vehicle Theft", collision_type="?",
        incident_severity="Major Damage", authorities_contacted="Police",
        incident_hour_of_the_day=22, number_of_vehicles_involved=1,
        property_damage="YES", bodily_injuries=1,
        witnesses=1, police_report_available="YES",
        total_claim_amount=28000, injury_claim=4000,
        property_claim=6000, vehicle_claim=18000,
        auto_make="Toyota", auto_year=2015,
    ),
}

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🔍 Predict a Claim")
st.markdown("Fill in the claim details below (or load a test scenario) and get an instant AI verdict.")

if not model_exists():
    st.error("⚠️ No model found. Go to **Train Model** page first and click Train.")
    st.stop()

# ── Form ───────────────────────────────────────────────────────────────────────
preset = SCENARIOS.get(scenario, {})
def v(key, default):
    return preset.get(key, default)

with st.form("predict_form", clear_on_submit=False):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**👤 Policyholder**")
        age                    = st.number_input("Age", 18, 80,     v("age", 35))
        months_as_customer     = st.number_input("Months as Customer", 1, 200, v("months_as_customer", 24))
        insured_education_level= st.selectbox("Education Level",
            ["High School","College","Masters","MD","PhD"],
            index=["High School","College","Masters","MD","PhD"].index(v("insured_education_level","College")))
        insured_occupation     = st.selectbox("Occupation",
            ["exec-managerial","tech-support","sales","craft-repair","transport-moving"],
            index=["exec-managerial","tech-support","sales","craft-repair","transport-moving"].index(v("insured_occupation","sales")))
        insured_relationship   = st.selectbox("Relationship",
            ["husband","wife","not-in-family","own-child","unmarried"],
            index=["husband","wife","not-in-family","own-child","unmarried"].index(v("insured_relationship","husband")))
        insured_hobbies        = st.selectbox("Hobbies",
            ["chess","cross-fit","golf","skydiving","camping","reading"],
            index=["chess","cross-fit","golf","skydiving","camping","reading"].index(v("insured_hobbies","chess")))

    with c2:
        st.markdown("**📋 Policy & Vehicle**")
        policy_deductable      = st.selectbox("Deductible (₹)", [500,1000,2000],
            index=[500,1000,2000].index(v("policy_deductable",1000)))
        policy_annual_premium  = st.number_input("Annual Premium (₹)", 100.0, 5000.0,
            float(v("policy_annual_premium",1200.0)), step=50.0)
        umbrella_limit         = st.selectbox("Umbrella Limit", [0,1000000,2000000],
            index=[0,1000000,2000000].index(v("umbrella_limit",0)))
        capital_gains          = st.selectbox("Capital Gains", [0,25000,50000,75000,100000],
            index=[0,25000,50000,75000,100000].index(v("capital_gains",0)))
        capital_loss           = st.selectbox("Capital Loss",  [0,-1000,-2000,-3000],
            index=[0,-1000,-2000,-3000].index(v("capital_loss",0)))
        auto_make              = st.selectbox("Vehicle Make",
            ["Honda","Toyota","Ford","Chevrolet","BMW","Mercedes","Audi"],
            index=["Honda","Toyota","Ford","Chevrolet","BMW","Mercedes","Audi"].index(v("auto_make","Honda")))
        auto_year              = st.number_input("Vehicle Year", 1990, 2024, v("auto_year",2015))

    with c3:
        st.markdown("**🚨 Incident Details**")
        incident_type          = st.selectbox("Incident Type",
            ["Single Vehicle Collision","Vehicle Theft","Multi-vehicle Collision","Parked Car"],
            index=["Single Vehicle Collision","Vehicle Theft","Multi-vehicle Collision","Parked Car"].index(v("incident_type","Single Vehicle Collision")))
        collision_type         = st.selectbox("Collision Type",
            ["Front Collision","Rear Collision","Side Collision","?"],
            index=["Front Collision","Rear Collision","Side Collision","?"].index(v("collision_type","Front Collision")))
        incident_severity      = st.selectbox("Severity",
            ["Minor Damage","Major Damage","Total Loss","Trivial Damage"],
            index=["Minor Damage","Major Damage","Total Loss","Trivial Damage"].index(v("incident_severity","Minor Damage")))
        authorities_contacted  = st.selectbox("Authorities Contacted",
            ["Police","Fire","Ambulance","None"],
            index=["Police","Fire","Ambulance","None"].index(v("authorities_contacted","Police")))
        incident_hour_of_the_day = st.slider("Hour of Incident (0=midnight)", 0, 23, v("incident_hour_of_the_day",14))
        number_of_vehicles_involved = st.slider("Vehicles Involved", 1, 4, v("number_of_vehicles_involved",1))
        bodily_injuries        = st.slider("Bodily Injuries", 0, 2, v("bodily_injuries",0))
        witnesses              = st.slider("Witnesses", 0, 3, v("witnesses",1))
        property_damage        = st.selectbox("Property Damage",["YES","NO"],
            index=["YES","NO"].index(v("property_damage","NO")))
        police_report_available= st.selectbox("Police Report Available",["YES","NO"],
            index=["YES","NO"].index(v("police_report_available","YES")))

    st.markdown("**💰 Claim Amounts**")
    cl1,cl2,cl3,cl4 = st.columns(4)
    total_claim_amount = cl1.number_input("Total Claim (₹)", 0, 100000, v("total_claim_amount",15000), step=500)
    injury_claim       = cl2.number_input("Injury Claim (₹)",0, 30000,  v("injury_claim",3000),       step=500)
    property_claim     = cl3.number_input("Property Claim (₹)",0,30000, v("property_claim",5000),     step=500)
    vehicle_claim      = cl4.number_input("Vehicle Claim (₹)",0,50000,  v("vehicle_claim",7000),      step=500)

    submitted = st.form_submit_button("🔍  Analyze This Claim", type="primary",
                                       use_container_width=True)

# ── Prediction Output ──────────────────────────────────────────────────────────
if submitted:
    claim = {
        "age": age, "months_as_customer": months_as_customer,
        "policy_deductable": policy_deductable,
        "policy_annual_premium": policy_annual_premium,
        "umbrella_limit": umbrella_limit, "capital_gains": capital_gains,
        "capital_loss": capital_loss,
        "insured_education_level": insured_education_level,
        "insured_occupation": insured_occupation,
        "insured_hobbies": insured_hobbies,
        "insured_relationship": insured_relationship,
        "incident_type": incident_type, "collision_type": collision_type,
        "incident_severity": incident_severity,
        "authorities_contacted": authorities_contacted,
        "incident_hour_of_the_day": incident_hour_of_the_day,
        "number_of_vehicles_involved": number_of_vehicles_involved,
        "property_damage": property_damage, "bodily_injuries": bodily_injuries,
        "witnesses": witnesses, "police_report_available": police_report_available,
        "total_claim_amount": total_claim_amount, "injury_claim": injury_claim,
        "property_claim": property_claim, "vehicle_claim": vehicle_claim,
        "auto_make": auto_make, "auto_year": auto_year,
    }

    with st.spinner("Analyzing claim..."):
        try:
            pred, proba, shap_vals = predict_claim(claim)
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.stop()

    pct = round(proba * 100, 1)
    st.markdown("---")
    st.subheader("🎯 Verdict")

    # ── Verdict + Gauge ───────────────────────────────────────────────────
    vcol, gcol = st.columns([1, 1])

    with vcol:
        if pred == 1:
            st.markdown(f"""
            <div class="fraud-banner">
                <div class="verdict-label" style="color:#fca5a5">⚠️ Fraud Alert</div>
                <div class="verdict-main" style="color:#f87171">FRAUDULENT CLAIM</div>
                <div class="verdict-prob" style="color:#fca5a5">{pct}%</div>
                <div class="verdict-sub" style="color:#fca5a5">fraud probability</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="legit-banner">
                <div class="verdict-label" style="color:#86efac">✅ Cleared</div>
                <div class="verdict-main" style="color:#4ade80">LEGITIMATE CLAIM</div>
                <div class="verdict-prob" style="color:#86efac">{pct}%</div>
                <div class="verdict-sub" style="color:#86efac">fraud probability</div>
            </div>""", unsafe_allow_html=True)

    with gcol:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"color": "#e2e8f0", "size": 36}},
            title={"text": "Fraud Risk Score", "font": {"color": "#94a3b8", "size": 14}},
            gauge={
                "axis":      {"range": [0, 100], "tickcolor": "#64748b"},
                "bar":       {"color": "#ef4444" if pred else "#22c55e"},
                "bgcolor":   "#1e293b",
                "bordercolor":"#334155",
                "steps": [
                    {"range": [0, 35],   "color": "#14532d"},
                    {"range": [35, 65],  "color": "#713f12"},
                    {"range": [65, 100], "color": "#450a0a"},
                ],
                "threshold": {"line": {"color": "#f8fafc","width": 3},
                              "thickness": 0.8, "value": 50},
            }
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                            height=260, margin=dict(t=20,b=10,l=20,r=20))
        st.plotly_chart(fig_g, use_container_width=True)

    # ── Auto-computed risk flags ───────────────────────────────────────────
    st.markdown("---")
    st.subheader("🚩 Auto-Detected Risk Flags")

    ratio = total_claim_amount / max(policy_annual_premium, 1)
    mismatch = abs(total_claim_amount - (injury_claim + property_claim + vehicle_claim))

    flags = []
    if ratio > 10:
        flags.append(("🔴", "Claim-to-premium ratio is extremely high",
                       f"₹{total_claim_amount:,} claimed vs ₹{policy_annual_premium:,.0f} premium ({ratio:.1f}x)"))
    elif ratio > 5:
        flags.append(("🟡", "Claim-to-premium ratio is elevated",
                       f"Ratio = {ratio:.1f}x (threshold: 5x)"))
    if witnesses == 0 and police_report_available == "NO":
        flags.append(("🔴", "No witnesses AND no police report",
                       "Zero corroborating evidence — highest fraud signal"))
    if incident_hour_of_the_day <= 5 or incident_hour_of_the_day >= 22:
        flags.append(("🟡", "Late-night incident",
                       f"Occurred at {incident_hour_of_the_day}:00 — suspicious timing"))
    if authorities_contacted == "None" and incident_severity in ["Major Damage","Total Loss"]:
        flags.append(("🔴", "Severe incident — no authorities contacted",
                       f"Severity: {incident_severity}, Authorities: None"))
    if mismatch > 5000:
        flags.append(("🟡", "Sub-claim amounts don't add up to total",
                       f"Mismatch of ₹{mismatch:,.0f}"))
    if months_as_customer < 6:
        flags.append(("🟡", "Very new customer",
                       f"Only {months_as_customer} months — fraud common early in policy lifecycle"))
    if not flags:
        flags.append(("🟢", "No major red flags detected", "Claim appears consistent with a genuine incident"))

    for icon, title_txt, detail in flags:
        color = "#ef444420" if icon == "🔴" else ("#f59e0b20" if icon == "🟡" else "#22c55e20")
        border = "#ef4444" if icon == "🔴" else ("#f59e0b" if icon == "🟡" else "#22c55e")
        st.markdown(f"""
        <div style="background:{color};border-left:4px solid {border};border-radius:0 10px 10px 0;
                    padding:12px 16px;margin-bottom:8px;">
            <strong style="color:#e2e8f0">{icon} {title_txt}</strong><br>
            <span style="color:#94a3b8;font-size:0.84rem">{detail}</span>
        </div>""", unsafe_allow_html=True)

    # ── SHAP Explanation ───────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("💡 Why did the model decide this? (SHAP Explanation)")

    if shap_vals:
        s1, s2 = st.columns(2)
        for i, (feat, val) in enumerate(shap_vals.items()):
            label  = get_feature_label(feat)
            is_up  = val > 0
            icon   = "🔺" if is_up else "🔻"
            effect = "Increases fraud probability" if is_up else "Decreases fraud probability"
            color_cls = "up" if is_up else "down"
            col = s1 if i % 2 == 0 else s2
            col.markdown(f"""
            <div class="reason-card {color_cls}">
                <div class="reason-icon">{icon}</div>
                <div class="reason-text">
                    <strong>{label}</strong>
                    <span>{effect} &nbsp;|&nbsp; Impact: {abs(val):.4f}</span>
                </div>
            </div>""", unsafe_allow_html=True)

        # SHAP bar chart
        feats  = [get_feature_label(k) for k in shap_vals]
        values = list(shap_vals.values())
        colors = ["#ef4444" if v > 0 else "#22c55e" for v in values]
        fig_s = go.Figure(go.Bar(
            x=values, y=feats, orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in values], textposition="outside"
        ))
        fig_s.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", height=340,
            xaxis_title="SHAP value (red = pushes toward FRAUD, green = toward LEGIT)",
            yaxis=dict(autorange="reversed"),
            margin=dict(t=10,b=10,l=10,r=80)
        )
        st.plotly_chart(fig_s, use_container_width=True)
        st.caption("SHAP (SHapley Additive Explanations) quantifies each feature's contribution to this specific prediction.")
    else:
        st.info("SHAP values not available for this model type — try Random Forest or XGBoost in Train Model.")

    # ── Claim summary ─────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Claim Summary")
    s1,s2,s3,s4 = st.columns(4)
    s1.metric("Total Claim",       f"₹{total_claim_amount:,}")
    s2.metric("Annual Premium",    f"₹{policy_annual_premium:,.0f}")
    s3.metric("Claim/Premium Ratio", f"{ratio:.1f}x",
              delta="HIGH ⚠️" if ratio > 5 else "Normal ✅",
              delta_color="inverse")
    s4.metric("Evidence Score",
              "None" if (witnesses==0 and police_report_available=="NO") else "Present",
              delta="Red Flag 🔴" if (witnesses==0 and police_report_available=="NO") else "OK ✅",
              delta_color="inverse")
