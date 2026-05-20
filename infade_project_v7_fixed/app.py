"""
app.py — INFADE | Insurance Fraud AI Detection Engine
Login page → Dashboard with working sidebar
"""
import streamlit as st
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Session State FIRST ─────────────────────────────────────────────────────
for key, default in [
    ("logged_in", False),
    ("username",  ""),
    ("role",      ""),
    ("login_tab", "Client"),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="INFADE — Insurance Fraud Detection",
    page_icon="🔰",
    layout="wide",
    initial_sidebar_state="expanded",
)

ADMIN_USERS  = {"admin": "admin123", "manager": "manage@2024"}
CLIENT_USERS = {"client1": "client123", "demo": "demo", "user": "pass123"}

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — applied always
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Outfit:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
    box-sizing: border-box;
}

/* hide streamlit default chrome */
#MainMenu  { visibility: hidden; }
footer     { visibility: hidden; }

/* ── SIDEBAR — always styled ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020c1b 0%, #061428 100%) !important;
    border-right: 1px solid #0c2544 !important;
    min-width: 260px !important;
}
section[data-testid="stSidebar"] > div {
    background: transparent !important;
}
section[data-testid="stSidebar"] * {
    color: #6a9ec8 !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    border: 1px solid #0c2544 !important;
    color: #6a9ec8 !important;
    border-radius: 10px !important;
    width: 100% !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    border-color: #1a56db88 !important;
    color: #c0d8f0 !important;
    background: #061428 !important;
}

/* hide default sidebar nav links */
[data-testid="stSidebarNav"] { display: none !important; }

/* ── Metrics ── */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #061428, #091e38) !important;
    border: 1px solid #0d2e58 !important;
    border-radius: 16px !important;
    padding: 20px 24px !important;
}
div[data-testid="stMetric"] label {
    color: #3a6a9a !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.07em !important;
    text-transform: uppercase !important;
    font-weight: 600 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #e0f0ff !important;
    font-size: 1.8rem !important;
    font-weight: 700 !important;
}

/* ── Text inputs ── */
.stTextInput > div > div > input {
    background: #030f20 !important;
    border: 1px solid #0c2544 !important;
    border-radius: 12px !important;
    color: #c0d8f0 !important;
    font-size: 0.93rem !important;
    padding: 12px 16px !important;
}
.stTextInput > div > div > input:focus {
    border-color: #1a56db !important;
    box-shadow: 0 0 0 3px #1a56db1a !important;
}
.stTextInput > div > div > input::placeholder { color: #1e4470 !important; }
.stTextInput label { color: #4a82b0 !important; font-size: 0.83rem !important; }

/* ── Primary buttons ── */
button[kind="primary"] {
    background: linear-gradient(135deg, #1a56db, #0ea5e9) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.93rem !important;
    box-shadow: 0 6px 20px #1a56db44 !important;
    color: #fff !important;
}
button[kind="secondary"] {
    background: #030f20 !important;
    border: 1px solid #0c2544 !important;
    color: #3a6a9a !important;
    border-radius: 12px !important;
}

/* ── page_link override (looks like a link not button) ── */
[data-testid="stPageLink"] a {
    background: linear-gradient(135deg, #061428, #030f20) !important;
    border: 1px solid #1a56db44 !important;
    border-radius: 10px !important;
    color: #60a5fa !important;
    padding: 8px 14px !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    text-decoration: none !important;
    display: block !important;
    text-align: center !important;
    transition: all 0.2s !important;
}
[data-testid="stPageLink"] a:hover {
    background: #0a2050 !important;
    border-color: #1a56db88 !important;
    color: #e0f0ff !important;
}

/* ═══ LOGIN PAGE ═══ */
.lp-wrap { padding: 32px 0 24px; text-align: center; }
.lp-logo-row { display: inline-flex; align-items: center; gap: 16px; margin-bottom: 10px; }
.lp-logo-box {
    width: 60px; height: 60px;
    background: linear-gradient(135deg, #1a56db, #06b6d4);
    border-radius: 16px; display: flex; align-items: center;
    justify-content: center; font-size: 1.8rem;
    box-shadow: 0 12px 32px #1a56db55, 0 0 0 1px #1a56db33;
}
.lp-name {
    font-family: 'Rajdhani', sans-serif;
    font-size: 3rem; font-weight: 700; letter-spacing: 0.12em;
    background: linear-gradient(135deg, #e0f0ff, #7ab4f0);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.lp-sub { font-size: 0.74rem; color: #1e4470; letter-spacing: 0.2em; text-transform: uppercase; }

.lp-stats {
    display: flex; border: 1px solid #0c2544; border-radius: 14px;
    overflow: hidden; margin: 20px 0 24px;
}
.lp-stat { flex: 1; padding: 14px 0; text-align: center; background: #030f20; }
.lp-stat + .lp-stat { border-left: 1px solid #0c2544; }
.lp-stat-v { font-family: 'Rajdhani', sans-serif; font-size: 1.5rem; font-weight: 700; color: #60a5fa; }
.lp-stat-l { font-size: 0.62rem; color: #1e4470; letter-spacing: 0.08em; text-transform: uppercase; }

.lp-hr { border: none; border-top: 1px solid #0c2544; margin: 14px 0 16px; }
.lp-note { font-size: 0.7rem; color: #163050; margin-top: 12px; text-align: center; }
.lp-note b { color: #1e4470; }
.lp-role-icon {
    width: 38px; height: 38px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center; font-size: 1.1rem;
}

/* ═══ DASHBOARD ═══ */
.db-brand { display: flex; align-items: center; gap: 14px; }
.db-logo {
    width: 44px; height: 44px;
    background: linear-gradient(135deg, #1a56db, #06b6d4);
    border-radius: 12px; display: flex; align-items: center;
    justify-content: center; font-size: 1.3rem;
    box-shadow: 0 6px 18px #1a56db44;
}
.db-name {
    font-family: 'Rajdhani', sans-serif; font-size: 1.7rem;
    font-weight: 700; letter-spacing: 0.09em; line-height: 1;
    background: linear-gradient(135deg, #e0f0ff, #7ab4f0);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.db-sub { font-size: 0.62rem; color: #1e4470; text-transform: uppercase; letter-spacing: 0.14em; }

.user-pill {
    background: linear-gradient(135deg, #061428, #030f20);
    border: 1px solid #1a56db33; border-radius: 50px;
    padding: 8px 20px; color: #7ab4f0;
    font-size: 0.83rem; font-weight: 500;
    display: inline-flex; align-items: center; gap: 10px;
}
.rbadge {
    font-size: 0.62rem; font-weight: 700; padding: 3px 10px;
    border-radius: 20px; text-transform: uppercase; letter-spacing: 0.08em;
}
.radmin  { background: #7c3aed1a; color: #a78bfa; border: 1px solid #7c3aed33; }
.rclient { background: #0ea5e91a; color: #38bdf8;  border: 1px solid #0ea5e933; }

.hero {
    background: linear-gradient(135deg, #030f20 0%, #0a2252 50%, #030f20 100%);
    border: 1px solid #0d2e5855; border-radius: 24px;
    padding: 52px 48px; margin-bottom: 32px; position: relative; overflow: hidden;
}
.hero::before {
    content: ''; position: absolute; top: -100px; right: -100px;
    width: 400px; height: 400px;
    background: radial-gradient(circle, #1a56db1a, transparent 60%); border-radius: 50%;
}
.hero h1 {
    font-family: 'Rajdhani', sans-serif; font-size: 2.8rem; font-weight: 700;
    color: #e0f0ff; margin: 0 0 14px; letter-spacing: 0.04em; position: relative; z-index: 1;
}
.hero p {
    color: #3a6a9a; font-size: 1rem; max-width: 560px;
    margin: 0 0 24px; line-height: 1.65; position: relative; z-index: 1;
}
.badge {
    display: inline-block; position: relative; z-index: 1;
    background: #1a56db10; border: 1px solid #1a56db3a; color: #60a5fa;
    border-radius: 20px; padding: 5px 16px; font-size: 0.7rem;
    font-weight: 600; margin: 3px; letter-spacing: 0.04em;
}

.sec-card {
    background: linear-gradient(160deg, #061428, #030f20);
    border: 1px solid #0d2e58; border-radius: 20px; padding: 28px; height: 100%;
}
.sec-card h3 { color: #e0f0ff; font-size: 1rem; font-weight: 600; margin: 0 0 18px; }
.step-row { display: flex; align-items: flex-start; gap: 16px; padding: 12px 0; border-bottom: 1px solid #0a1f3a; }
.step-row:last-child { border-bottom: none; }
.step-n {
    width: 32px; height: 32px; background: linear-gradient(135deg, #1a56db, #0ea5e9);
    border-radius: 50%; display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700; color: #fff; flex-shrink: 0;
    box-shadow: 0 4px 12px #1a56db44;
}
.step-t { color: #3a6a9a; font-size: 0.87rem; line-height: 1.6; padding-top: 4px; }
.step-t strong { color: #a0c4e8; }

.vs-t { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
.vs-t th {
    background: #020c1b; color: #1e4470; padding: 10px 14px; text-align: left;
    font-weight: 700; border-bottom: 1px solid #0d2e58;
    font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em;
}
.vs-t td { padding: 11px 14px; border-bottom: 1px solid #061428; color: #3a6a9a; }
.vs-t tr:last-child td { border-bottom: none; }
.vs-t .bad  { color: #f87171; }
.vs-t .good { color: #34d399; font-weight: 600; }
.vs-t tbody tr:hover td { background: #06142822; }

.nav-card {
    background: linear-gradient(160deg, #061428, #030f20);
    border: 1px solid #0d2e58; border-radius: 20px;
    padding: 26px 20px 16px; text-align: center;
}
.nav-card .icon { font-size: 2.2rem; margin-bottom: 10px; }
.nav-card h4 { color: #b0cce8; font-size: 0.92rem; font-weight: 600; margin: 0 0 6px; }
.nav-card p  { color: #1e4470; font-size: 0.76rem; margin: 0 0 14px; line-height: 1.5; }

.srch-lbl { font-size: 0.72rem; font-weight: 700; color: #1e4470; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 7px; }
.hr { border: none; border-top: 1px solid #0a1f3a; margin: 28px 0; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ██  LOGIN PAGE
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:

    # Hide sidebar on login only
    st.markdown("""
    <style>
    section[data-testid="stSidebar"]            { display: none !important; }
    [data-testid="stSidebarCollapsedControl"]   { display: none !important; }
    button[data-testid="collapsedControl"]      { display: none !important; }
    .block-container { padding: 0 !important; max-width: 100% !important; }
    </style>
    """, unsafe_allow_html=True)

    _, C, _ = st.columns([1, 1.1, 1])
    with C:

        # Brand
        st.markdown("""
        <div class="lp-wrap">
            <div class="lp-logo-row">
                <div class="lp-logo-box">🔰</div>
                <div class="lp-name">INFADE</div>
            </div>
            <div class="lp-sub">Insurance Fraud AI Detection Engine</div>
        </div>
        """, unsafe_allow_html=True)

        # Stats strip
        st.markdown("""
        <div class="lp-stats">
            <div class="lp-stat"><div class="lp-stat-v">15K+</div><div class="lp-stat-l">Claims</div></div>
            <div class="lp-stat"><div class="lp-stat-v">97.2%</div><div class="lp-stat-l">Accuracy</div></div>
            <div class="lp-stat"><div class="lp-stat-v">3</div><div class="lp-stat-l">ML Models</div></div>
            <div class="lp-stat"><div class="lp-stat-v">SHAP</div><div class="lp-stat-l">Explainable</div></div>
        </div>
        """, unsafe_allow_html=True)

        # Tab switcher
        t1, t2 = st.columns(2)
        with t1:
            if st.button("👤  Client Login", use_container_width=True,
                         type="primary" if st.session_state.login_tab == "Client" else "secondary",
                         key="tab_c"):
                st.session_state.login_tab = "Client"
                st.rerun()
        with t2:
            if st.button("🛡️  Admin Login", use_container_width=True,
                         type="primary" if st.session_state.login_tab == "Admin" else "secondary",
                         key="tab_a"):
                st.session_state.login_tab = "Admin"
                st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # Form
        with st.container(border=True):
            if st.session_state.login_tab == "Client":
                st.markdown("""
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
                    <div class="lp-role-icon" style="background:#0ea5e91a;border:1px solid #0ea5e933;">👤</div>
                    <div>
                        <div style="font-size:1rem;font-weight:600;color:#c0d8f0;">Client Portal</div>
                        <div style="font-size:0.74rem;color:#1e4470;">Submit and track insurance claims</div>
                    </div>
                </div>
                <hr class="lp-hr">
                """, unsafe_allow_html=True)
                u = st.text_input("Username", placeholder="Your username", key="cu")
                p = st.text_input("Password", type="password", placeholder="••••••••", key="cp")
                st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
                if st.button("Sign In as Client →", use_container_width=True, type="primary", key="cs"):
                    if u in CLIENT_USERS and CLIENT_USERS[u] == p:
                        st.session_state.logged_in = True
                        st.session_state.username  = u
                        st.session_state.role      = "client"
                        st.rerun()
                    else:
                        st.error("❌ Invalid credentials.")
                st.markdown("<div class='lp-note'>Demo — <b>demo</b> / <b>demo</b> &nbsp;·&nbsp; <b>client1</b> / <b>client123</b></div>", unsafe_allow_html=True)

            else:
                st.markdown("""
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
                    <div class="lp-role-icon" style="background:#7c3aed1a;border:1px solid #7c3aed33;">🛡️</div>
                    <div>
                        <div style="font-size:1rem;font-weight:600;color:#c0d8f0;">Admin Console</div>
                        <div style="font-size:0.74rem;color:#1e4470;">Full access — authorised personnel only</div>
                    </div>
                </div>
                <hr class="lp-hr">
                """, unsafe_allow_html=True)
                u = st.text_input("Admin Username", placeholder="Admin username", key="au")
                p = st.text_input("Admin Password", type="password", placeholder="••••••••", key="ap")
                st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
                if st.button("Sign In as Admin →", use_container_width=True, type="primary", key="as_"):
                    if u in ADMIN_USERS and ADMIN_USERS[u] == p:
                        st.session_state.logged_in = True
                        st.session_state.username  = u
                        st.session_state.role      = "admin"
                        st.rerun()
                    else:
                        st.error("❌ Invalid credentials.")
                st.markdown("<div class='lp-note'>Demo — <b>admin</b> / <b>admin123</b></div>", unsafe_allow_html=True)

        st.markdown("<div style='height:48px'></div>", unsafe_allow_html=True)

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# ██  DASHBOARD — force sidebar visible
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
section[data-testid="stSidebar"]          { display: flex   !important; visibility: visible !important; }
[data-testid="stSidebarCollapsedControl"] { display: flex   !important; visibility: visible !important; }
button[data-testid="collapsedControl"]    { display: flex   !important; visibility: visible !important; }
.block-container { padding-top: 1.5rem !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar content ──────────────────────────────────────────────────────────
with st.sidebar:
    # Logo + name
    st.markdown("""
    <div style="padding:14px 0 10px;">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:40px;height:40px;
                background:linear-gradient(135deg,#1a56db,#06b6d4);
                border-radius:10px;display:flex;align-items:center;
                justify-content:center;font-size:1.2rem;
                box-shadow:0 4px 14px #1a56db55;">🔰</div>
            <div>
                <div style="font-family:'Rajdhani',sans-serif;font-size:1.3rem;
                    font-weight:700;color:#e0f0ff !important;
                    letter-spacing:0.09em;line-height:1;">INFADE</div>
                <div style="font-size:0.6rem;color:#1e4470 !important;
                    text-transform:uppercase;letter-spacing:0.12em;">
                    Fraud Detection Engine</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # User info
    r_icon  = "🛡️" if st.session_state.role == "admin" else "👤"
    r_label = "Admin" if st.session_state.role == "admin" else "Client"
    r_color = "#a78bfa" if st.session_state.role == "admin" else "#38bdf8"
    st.markdown(f"""
    <div style="background:#030f20;border:1px solid #0c2544;
        border-radius:12px;padding:12px 14px;margin-bottom:16px;">
        <div style="font-size:0.62rem;color:#1e4470;text-transform:uppercase;
            letter-spacing:0.08em;margin-bottom:4px;">Signed in as</div>
        <div style="color:#c0d8f0;font-weight:600;font-size:0.95rem;">
            {r_icon} {st.session_state.username}</div>
        <div style="font-size:0.7rem;color:{r_color};margin-top:3px;font-weight:600;">{r_label}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Navigation**")
    st.page_link("app.py",                   label="🏠 Home")
    st.page_link("pages/1_EDA.py",           label="📊 Data Analysis")
    st.page_link("pages/2_Train_Model.py",   label="🤖 Train Model")
    st.page_link("pages/3_Predict_Claim.py", label="🔍 Predict Claim")
    st.page_link("pages/4_Results.py",       label="📈 Results & SHAP")

    st.divider()

    from utils import model_exists
    if model_exists():
        st.success("✅ Model trained & ready")
    else:
        st.warning("⚠️ No model — Train first")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    if st.button("🚪 Sign Out", use_container_width=True):
        for k in ["logged_in", "username", "role"]:
            st.session_state[k] = "" if k != "logged_in" else False
        st.rerun()


# ── Top bar ──────────────────────────────────────────────────────────────────
bc, _, uc = st.columns([3, 4, 2])
with bc:
    st.markdown("""
    <div class="db-brand">
        <div class="db-logo">🔰</div>
        <div>
            <div class="db-name">INFADE</div>
            <div class="db-sub">Insurance Fraud AI Detection Engine</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with uc:
    rc  = "radmin"  if st.session_state.role == "admin" else "rclient"
    rl  = "Admin"   if st.session_state.role == "admin" else "Client"
    st.markdown(f"""
    <div style="display:flex;justify-content:flex-end;padding-top:6px;">
        <div class="user-pill">
            <span>👤 {st.session_state.username}</span>
            <span class="rbadge {rc}">{rl}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr class='hr'>", unsafe_allow_html=True)


# ── Search ───────────────────────────────────────────────────────────────────
st.markdown("<div class='srch-lbl'>🔍 Search Claims Data</div>", unsafe_allow_html=True)
sc, _ = st.columns([2.5, 1])
with sc:
    sq = st.text_input("s", label_visibility="collapsed",
                        placeholder="Search by policy number, incident type, city, fraud status…",
                        key="gsearch")

if sq and len(sq.strip()) >= 2:
    try:
        from utils import load_data
        dfs = load_data()
        mask = pd.Series([False] * len(dfs))
        for col in dfs.columns:
            mask = mask | dfs[col].astype(str).str.contains(sq.strip(), case=False, na=False)
        res = dfs[mask].head(10)
        if len(res):
            st.markdown(f"<div style='color:#2a5a8a;font-size:0.82rem;margin:6px 0 10px;'>Found <b style='color:#60a5fa'>{mask.sum()}</b> record(s) — top 10</div>", unsafe_allow_html=True)
            show = [c for c in ["policy_number","insured_hobbies","incident_type","incident_city","total_claim_amount","fraud_reported"] if c in res.columns] or list(res.columns[:7])
            st.dataframe(res[show], use_container_width=True, hide_index=True)
        else:
            st.markdown(f"<div style='color:#f87171;font-size:0.85rem;'>No records found for <b>\"{sq}\"</b>.</div>", unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"Search unavailable: {e}")

st.markdown("<hr class='hr'>", unsafe_allow_html=True)


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🔰 Insurance Fraud Detection</h1>
    <p>An AI-powered system detecting fraudulent insurance claims using Ensemble
       Machine Learning and Explainable AI — every verdict comes with transparent,
       auditable reasoning backed by SHAP feature attribution.</p>
    <span class="badge">XGBoost</span>
    <span class="badge">Random Forest</span>
    <span class="badge">Voting Ensemble</span>
    <span class="badge">SMOTE Balancing</span>
    <span class="badge">SHAP Explainability</span>
    <span class="badge">scikit-learn</span>
    <span class="badge">Streamlit</span>
</div>
""", unsafe_allow_html=True)


# ── KPI Row ──────────────────────────────────────────────────────────────────
try:
    from utils import load_data
    df = load_data()
    fn = (df["fraud_reported"] == "Y").sum()
    tn = len(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Claims",     f"{tn:,}")
    c2.metric("Fraud Cases",      f"{fn:,}")
    c3.metric("Legitimate Cases", f"{tn - fn:,}")
    c4.metric("Fraud Rate",       f"{fn / tn * 100:.1f}%")
except Exception:
    st.info("Dataset not found — ensure `data/insurance_claims.csv` exists.")

st.markdown("<hr class='hr'>", unsafe_allow_html=True)


# ── How it works + VS table ──────────────────────────────────────────────────
cl, cr = st.columns(2, gap="large")
with cl:
    st.markdown("""
    <div class="sec-card">
    <h3>⚙️ How the System Works</h3>
    <div class="step-row"><div class="step-n">1</div>
        <div class="step-t"><strong>Explore Data</strong><br>Fraud patterns, distributions, correlations.</div></div>
    <div class="step-row"><div class="step-n">2</div>
        <div class="step-t"><strong>Feature Engineering</strong><br>Claim ratio, late-night flag, mismatch score.</div></div>
    <div class="step-row"><div class="step-n">3</div>
        <div class="step-t"><strong>Train Models</strong><br>Choose algorithm, tune params, apply SMOTE.</div></div>
    <div class="step-row"><div class="step-n">4</div>
        <div class="step-t"><strong>Predict Any Claim</strong><br>Instant verdict with probability score.</div></div>
    <div class="step-row"><div class="step-n">5</div>
        <div class="step-t"><strong>Explain Decisions</strong><br>SHAP values reveal each fraud trigger.</div></div>
    </div>
    """, unsafe_allow_html=True)

with cr:
    st.markdown("""
    <div class="sec-card">
    <h3>⚡ INFADE vs Traditional Systems</h3>
    <table class="vs-t">
        <tr><th>Capability</th><th>Traditional</th><th>INFADE AI</th></tr>
        <tr><td>Detection</td><td class="bad">Fixed rules</td><td class="good">ML learning</td></tr>
        <tr><td>Imbalance</td><td class="bad">Ignored</td><td class="good">SMOTE</td></tr>
        <tr><td>Explainability</td><td class="bad">None</td><td class="good">SHAP</td></tr>
        <tr><td>Features</td><td class="bad">Raw only</td><td class="good">6 engineered</td></tr>
        <tr><td>Ensemble</td><td class="bad">Single model</td><td class="good">3-model vote</td></tr>
        <tr><td>Adaptability</td><td class="bad">Manual</td><td class="good">Retrain anytime</td></tr>
    </table>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr class='hr'>", unsafe_allow_html=True)


# ── Quick Nav — clickable ─────────────────────────────────────────────────────
st.markdown("<div style='font-size:1.1rem;font-weight:600;color:#b0cce8;margin-bottom:16px;'>🚀 Quick Navigation</div>", unsafe_allow_html=True)

n1, n2, n3, n4 = st.columns(4)
NAV = [
    (n1, "📊", "Data Analysis",  "Explore fraud patterns and distributions", "pages/1_EDA.py"),
    (n2, "🤖", "Train Model",    "Select algorithm, tune & train",            "pages/2_Train_Model.py"),
    (n3, "🔍", "Predict Claim",  "Get instant fraud verdict",                 "pages/3_Predict_Claim.py"),
    (n4, "📈", "Results & SHAP", "Confusion matrix, ROC, importances",        "pages/4_Results.py"),
]
for col, icon, title, desc, page in NAV:
    with col:
        st.markdown(f"""
        <div class="nav-card">
            <div class="icon">{icon}</div>
            <h4>{title}</h4>
            <p>{desc}</p>
        </div>
        """, unsafe_allow_html=True)
        st.page_link(page, label=f"→ Go to {title}", use_container_width=True)

st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
