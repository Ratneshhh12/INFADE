"""
theme.py — Shared CSS injector for all INFADE pages
"""
SHARED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Outfit:wght@300;400;500;600;700&display=swap');

*, html, body, [class*="css"] { font-family: 'Outfit', sans-serif !important; }

/* dark background */
.stApp { background: #030b18; }
#MainMenu, footer { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#030b18 0%,#071628 100%);
    border-right: 1px solid #0f2d52;
}
[data-testid="stSidebar"] * { color: #7aaed4 !important; }
[data-testid="stSidebarNav"] { display: none !important; }

/* Metrics */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg,#071628,#0a1f3a);
    border: 1px solid #0f3060; border-radius: 16px; padding: 18px 22px;
}
div[data-testid="stMetric"] label {
    color: #4a82b0 !important; font-size: 0.77rem;
    letter-spacing: 0.05em; text-transform: uppercase;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #e8f4ff !important; font-size: 1.6rem; font-weight:700;
}

/* Inputs */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div > div,
.stNumberInput > div > div > input {
    background: #071628 !important;
    border: 1px solid #0f2d52 !important;
    border-radius: 10px !important;
    color: #c0d8f0 !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #1a56db !important;
    box-shadow: 0 0 0 2px #1a56db22 !important;
}

/* Buttons */
button[kind="primary"] {
    background: linear-gradient(135deg,#1a56db,#0ea5e9) !important;
    border: none !important; border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 16px #1a56db44 !important;
    color: #fff !important;
}
button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid #0f2d52 !important;
    color: #4a82b0 !important; border-radius: 10px !important;
}

/* Cards */
.card {
    background: linear-gradient(160deg,#071628,#040e1e);
    border: 1px solid #0f2d52; border-radius: 18px; padding: 24px;
}
.card h3 { color:#e8f4ff; font-size:1rem; font-weight:600; margin:0 0 14px; }

/* Page title */
.page-title {
    font-family:'Rajdhani',sans-serif;
    font-size:2rem; font-weight:700; color:#e8f4ff; letter-spacing:0.04em;
    margin-bottom: 4px;
}
.page-sub { color:#3a6a9a; font-size:0.85rem; margin-bottom:20px; }

/* Divider */
.divider { border:none; border-top:1px solid #0a1f3a; margin:22px 0; }

/* Alert tags */
.tag-red   { background:#ef444420; color:#f87171; border:1px solid #ef444444; border-radius:6px; padding:2px 10px; font-size:0.75rem; font-weight:600; }
.tag-yellow{ background:#f59e0b20; color:#fbbf24; border:1px solid #f59e0b44; border-radius:6px; padding:2px 10px; font-size:0.75rem; font-weight:600; }
.tag-green { background:#10b98120; color:#34d399; border:1px solid #10b98144; border-radius:6px; padding:2px 10px; font-size:0.75rem; font-weight:600; }
</style>
"""

SIDEBAR_NAV = """
<div style="padding:12px 0 6px;">
    <div style="display:flex;align-items:center;gap:10px;">
        <div style="width:34px;height:34px;background:linear-gradient(135deg,#1a56db,#06b6d4);
                    border-radius:9px;display:flex;align-items:center;justify-content:center;
                    font-size:1.05rem;box-shadow:0 4px 12px #1a56db44;">🔰</div>
        <div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:1.2rem;font-weight:700;
                        color:#e8f4ff;letter-spacing:0.08em;line-height:1;">INFADE</div>
            <div style="font-size:0.6rem;color:#2a5a8a;text-transform:uppercase;
                        letter-spacing:0.1em;">Fraud Detection Engine</div>
        </div>
    </div>
</div>
"""

def inject(st_obj):
    st_obj.markdown(SHARED_CSS, unsafe_allow_html=True)

def sidebar_brand(st_obj):
    st_obj.markdown(SIDEBAR_NAV, unsafe_allow_html=True)
    st_obj.markdown("---")
    st_obj.page_link("app.py",                     label="🏠 Home")
    st_obj.page_link("pages/1_EDA.py",             label="📊 Data Analysis")
    st_obj.page_link("pages/2_Train_Model.py",     label="🤖 Train Model")
    st_obj.page_link("pages/3_Predict_Claim.py",   label="🔍 Predict Claim")
    st_obj.page_link("pages/4_Results.py",         label="📈 Results & SHAP")
    st_obj.page_link("pages/5_Alerts.py",          label="🔔 Live Alerts")
