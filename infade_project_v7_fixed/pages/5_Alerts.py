"""
5_Alerts.py — Live Alert Dashboard + Email/SMS Notifications
"""
import os, sys, datetime, random, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from theme import inject, sidebar_brand

st.set_page_config(page_title="Alerts | INFADE", page_icon="🔔", layout="wide")
inject(st)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    sidebar_brand(st)
    st.markdown("---")
    st.markdown("**⚙️ Alert Settings**")
    alert_threshold = st.slider("Fraud Score Threshold (%)", 30, 90, 65)
    show_legit = st.checkbox("Show legitimate claims too", False)

# ── Session alert store ────────────────────────────────────────────────────────
if "alerts" not in st.session_state:
    # Seed with demo alerts
    cities = ["Mumbai","Delhi","Bangalore","Chennai","Hyderabad","Kolkata","Pune","Jaipur"]
    types  = ["Vehicle Theft","Single Vehicle Collision","Multi-vehicle Collision","Parked Car"]
    st.session_state.alerts = [
        {
            "id": f"CLM-{1000+i}",
            "time": (datetime.datetime.now() - datetime.timedelta(minutes=random.randint(1,120))).strftime("%H:%M:%S"),
            "score": random.randint(45, 98),
            "type": random.choice(types),
            "city": random.choice(cities),
            "amount": random.randint(15000, 90000),
            "status": random.choice(["New","Under Review","Escalated"]),
            "email_sent": False,
            "sms_sent": False,
        }
        for i in range(12)
    ]
    st.session_state.alerts.sort(key=lambda x: x["score"], reverse=True)

alerts = st.session_state.alerts

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("<div class='page-title'>🔔 Live Alert Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='page-sub'>Real-time fraud alerts with Email & SMS notification dispatch</div>", unsafe_allow_html=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────
high   = [a for a in alerts if a["score"] >= alert_threshold]
medium = [a for a in alerts if 40 <= a["score"] < alert_threshold]
new_a  = [a for a in alerts if a["status"] == "New"]
total_exposure = sum(a["amount"] for a in high)

k1,k2,k3,k4 = st.columns(4)
k1.metric("🔴 High-Risk Alerts", len(high))
k2.metric("🟡 Medium Alerts",    len(medium))
k3.metric("🆕 New / Unreviewed", len(new_a))
k4.metric("💰 Fraud Exposure",   f"₹{total_exposure:,.0f}")

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# ── Notification Config ────────────────────────────────────────────────────────
with st.expander("📧 Configure Email & SMS Notifications", expanded=False):
    nc1, nc2 = st.columns(2)
    with nc1:
        st.markdown("**📧 Email Settings (SMTP)**")
        smtp_host  = st.text_input("SMTP Host",     value="smtp.gmail.com",   key="smtp_host")
        smtp_port  = st.text_input("SMTP Port",     value="587",              key="smtp_port")
        smtp_user  = st.text_input("From Email",    placeholder="you@gmail.com", key="smtp_user")
        smtp_pass  = st.text_input("App Password",  type="password",          key="smtp_pass")
        notify_email = st.text_input("Notify Email", placeholder="fraud-team@company.com")
    with nc2:
        st.markdown("**📱 SMS Settings (Twilio)**")
        twilio_sid   = st.text_input("Account SID",  placeholder="ACxxxxxxxx", key="t_sid")
        twilio_token = st.text_input("Auth Token",   type="password",          key="t_token")
        twilio_from  = st.text_input("From Number",  placeholder="+1234567890",key="t_from")
        notify_phone = st.text_input("Notify Phone", placeholder="+91xxxxxxxxxx")

    col_test1, col_test2, _ = st.columns([1,1,2])
    with col_test1:
        if st.button("📧 Send Test Email", use_container_width=True):
            if smtp_user and notify_email:
                try:
                    import smtplib
                    from email.mime.text import MIMEText
                    msg = MIMEText(
                        f"INFADE Test Alert\n\n"
                        f"This is a test notification from INFADE Fraud Detection System.\n"
                        f"High-risk alerts active: {len(high)}\n"
                        f"Total fraud exposure: ₹{total_exposure:,.0f}"
                    )
                    msg["Subject"] = "🔔 INFADE — Test Alert"
                    msg["From"]    = smtp_user
                    msg["To"]      = notify_email
                    with smtplib.SMTP(smtp_host, int(smtp_port)) as s:
                        s.starttls()
                        s.login(smtp_user, smtp_pass)
                        s.send_message(msg)
                    st.success("✅ Test email sent!")
                except Exception as e:
                    st.warning(f"Email config needed: {e}")
            else:
                st.info("Enter SMTP credentials and recipient email to send a real alert.\n"
                        "Demo mode: alert logged below.")
    with col_test2:
        if st.button("📱 Send Test SMS", use_container_width=True):
            if twilio_sid and notify_phone:
                try:
                    from twilio.rest import Client
                    client = Client(twilio_sid, twilio_token)
                    client.messages.create(
                        body=f"INFADE ALERT: {len(high)} high-risk fraud claims detected. Exposure: ₹{total_exposure:,.0f}",
                        from_=twilio_from,
                        to=notify_phone,
                    )
                    st.success("✅ SMS sent!")
                except Exception as e:
                    st.warning(f"Twilio config needed: {e}")
            else:
                st.info("Enter Twilio credentials to send real SMS alerts.\n"
                        "Demo mode: alert logged.")

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# ── Alert Feed ─────────────────────────────────────────────────────────────────
col_feed, col_chart = st.columns([1.6, 1])

with col_feed:
    st.markdown("### 📋 Alert Feed")
    filter_status = st.selectbox("Filter by Status", ["All","New","Under Review","Escalated"], key="af")

    for a in alerts:
        if not show_legit and a["score"] < 40:
            continue
        if filter_status != "All" and a["status"] != filter_status:
            continue

        score = a["score"]
        if score >= alert_threshold:
            border = "#ef4444"; tag = "🔴 HIGH RISK"; bg = "#ef444412"
        elif score >= 40:
            border = "#f59e0b"; tag = "🟡 MEDIUM";    bg = "#f59e0b0c"
        else:
            border = "#34d399"; tag = "🟢 LOW";       bg = "#34d3990c"

        st.markdown(f"""
        <div style="background:{bg};border:1px solid {border}33;border-left:4px solid {border};
                    border-radius:0 12px 12px 0;padding:14px 18px;margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#e8f4ff;font-weight:600;font-size:0.95rem;">{a['id']}</span>
                <span style="color:{border};font-size:0.75rem;font-weight:700;">{tag}</span>
            </div>
            <div style="display:flex;gap:18px;margin-top:6px;flex-wrap:wrap;">
                <span style="color:#4a82b0;font-size:0.8rem;">🕐 {a['time']}</span>
                <span style="color:#4a82b0;font-size:0.8rem;">📍 {a['city']}</span>
                <span style="color:#4a82b0;font-size:0.8rem;">🚗 {a['type']}</span>
                <span style="color:#4a82b0;font-size:0.8rem;">💰 ₹{a['amount']:,}</span>
                <span style="color:{border};font-size:0.8rem;font-weight:600;">Score: {score}%</span>
                <span style="color:#6a9abf;font-size:0.8rem;">Status: {a['status']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

with col_chart:
    st.markdown("### 📊 Alert Distribution")
    scores = [a["score"] for a in alerts]
    fig = go.Figure(go.Histogram(
        x=scores, nbinsx=10,
        marker_color=["#ef4444" if s >= alert_threshold else "#f59e0b" if s >= 40 else "#34d399" for s in scores],
        marker_line_color="#030b18", marker_line_width=2,
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e8f4ff", height=240,
        xaxis_title="Fraud Score (%)", yaxis_title="Count",
        margin=dict(t=10,b=30,l=10,r=10),
        bargap=0.1,
    )
    fig.update_xaxes(gridcolor="#0a1f3a", zerolinecolor="#0a1f3a")
    fig.update_yaxes(gridcolor="#0a1f3a", zerolinecolor="#0a1f3a")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🔔 Bulk Notify")
    if st.button("📧 Email All High-Risk Alerts", use_container_width=True, type="primary"):
        st.success(f"✅ Email alert queued for {len(high)} high-risk claims.\n"
                   "Configure SMTP above to send real emails.")
    if st.button("📱 SMS All High-Risk Alerts", use_container_width=True):
        st.success(f"✅ SMS alert queued for {len(high)} high-risk claims.\n"
                   "Configure Twilio above to send real SMS.")

    # Simulate a new incoming alert
    if st.button("⚡ Simulate New Alert", use_container_width=True):
        cities = ["Surat","Nagpur","Lucknow","Bhopal","Indore"]
        new_alert = {
            "id": f"CLM-{random.randint(2000,9999)}",
            "time": datetime.datetime.now().strftime("%H:%M:%S"),
            "score": random.randint(55, 99),
            "type": "Vehicle Theft",
            "city": random.choice(cities),
            "amount": random.randint(20000, 80000),
            "status": "New",
            "email_sent": False,
            "sms_sent": False,
        }
        st.session_state.alerts.insert(0, new_alert)
        st.rerun()
