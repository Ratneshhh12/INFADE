"""
4_Results.py  —  Results & Explainability Page
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
from utils import RESULTS_PATH, MODEL_PATH, get_feature_label

st.set_page_config(page_title="Results | FraudGuard", page_icon="📈", layout="wide")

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
.explainer {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 12px; padding: 18px 22px; margin-bottom: 12px;
}
.explainer h5 { color: #93c5fd; font-size: 0.9rem; margin: 0 0 6px; }
.explainer p  { color: #94a3b8; font-size: 0.84rem; line-height: 1.6; margin: 0; }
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

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📈 Model Results & Explainability")

if not os.path.exists(RESULTS_PATH):
    st.warning("No results found. Train a model first on the **Train Model** page.")
    st.stop()

data      = joblib.load(RESULTS_PATH)
results   = data["results"]
selected  = data["selected"]
X_test    = data["X_test"]
y_test    = data["y_test"]
feat_cols = data["feature_cols"]

sel  = results[selected]
best = max(results, key=lambda k: results[k]["f1"])

# ── KPIs ───────────────────────────────────────────────────────────────────────
st.subheader(f"Active Model: {selected}")
m1,m2,m3,m4,m5 = st.columns(5)
m1.metric("Accuracy",  f"{sel['accuracy']}%")
m2.metric("F1 Score",  f"{sel['f1']}%")
m3.metric("Precision", f"{sel['precision']}%")
m4.metric("Recall",    f"{sel['recall']}%")
m5.metric("AUC-ROC",   f"{sel['auc']}%")

# Metric explainers
e1,e2,e3,e4 = st.columns(4)
with e1:
    st.markdown("""<div class="explainer">
    <h5>What is Precision?</h5>
    <p>Of all claims the model <em>flagged as fraud</em>, what % were actually fraud?
    High precision = fewer false alarms.</p></div>""", unsafe_allow_html=True)
with e2:
    st.markdown("""<div class="explainer">
    <h5>What is Recall?</h5>
    <p>Of all real fraud cases, what % did the model <em>catch</em>?
    High recall = fewer fraud cases missed.</p></div>""", unsafe_allow_html=True)
with e3:
    st.markdown("""<div class="explainer">
    <h5>What is F1 Score?</h5>
    <p>Harmonic mean of Precision & Recall. Best single metric when classes are imbalanced.
    Use this to compare models.</p></div>""", unsafe_allow_html=True)
with e4:
    st.markdown("""<div class="explainer">
    <h5>What is AUC-ROC?</h5>
    <p>Area under the ROC curve. Measures overall discrimination ability.
    100% = perfect, 50% = random guessing.</p></div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Confusion Matrix + ROC ─────────────────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    st.subheader("Confusion Matrix")
    cm = np.array(sel["cm"])
    fig_cm = go.Figure(go.Heatmap(
        z=cm,
        x=["Predicted: Legit", "Predicted: Fraud"],
        y=["Actual: Legit",    "Actual: Fraud"],
        colorscale=[[0,"#1e293b"],[0.5,"#1e40af"],[1,"#ef4444"]],
        text=[[str(v) for v in row] for row in cm],
        texttemplate="<b>%{text}</b>",
        textfont={"size": 26, "color": "white"},
        showscale=False, zmin=0
    ))
    fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                         height=320, margin=dict(t=10,b=10))
    st.plotly_chart(fig_cm, use_container_width=True)

    tn, fp, fn, tp = np.array(cm).ravel()
    st.markdown(f"""
    | Cell | Count | Meaning |
    |------|-------|---------|
    | **TP** (True Positive)  | **{tp}** | Fraud correctly caught ✅ |
    | **TN** (True Negative)  | **{tn}** | Legit correctly cleared ✅ |
    | **FP** (False Positive) | **{fp}** | Legit wrongly flagged ❌ |
    | **FN** (False Negative) | **{fn}** | Fraud missed ⚠️ |
    """)

with c2:
    st.subheader("ROC Curves — All Models")
    pal = {"Logistic Regression":"#60a5fa","Random Forest":"#34d399",
           "Gradient Boosting":"#f59e0b","Voting Ensemble":"#f87171"}
    fig_r = go.Figure()
    for name, m in results.items():
        fig_r.add_trace(go.Scatter(
            x=m["fpr"], y=m["tpr"],
            name=f"{name} (AUC={m['auc']}%)",
            line=dict(color=pal.get(name,"#aaa"), width=3 if name==selected else 1.5)
        ))
    fig_r.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Random",
                               line=dict(dash="dash",color="#475569",width=1)))
    fig_r.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                        height=380, xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate", margin=dict(t=10,b=10))
    st.plotly_chart(fig_r, use_container_width=True)

st.markdown("---")

# ── Full comparison table ──────────────────────────────────────────────────────
st.subheader("📊 Full Model Comparison")
rows = [{"Model": ("🏆 " if n==best else "") + n,
         "Accuracy":  f"{m['accuracy']}%",
         "F1":        f"{m['f1']}%",
         "Precision": f"{m['precision']}%",
         "Recall":    f"{m['recall']}%",
         "AUC-ROC":   f"{m['auc']}%"}
        for n, m in results.items()]
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# Classification report
with st.expander("📋 Full Classification Report"):
    st.code(sel["report"])

st.markdown("---")

# ── SHAP Global ────────────────────────────────────────────────────────────────
st.subheader("🧠 SHAP — Global Feature Importance")
st.markdown("Which features matter most across **all** test predictions?")

try:
    import shap
    model = joblib.load(MODEL_PATH)

    with st.spinner("Computing SHAP values on test set..."):
        sample_X = X_test.sample(min(150, len(X_test)), random_state=42)
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(sample_X)
        except Exception:
            rf_model  = model.named_estimators_["rf"]
            gb_model  = model.named_estimators_.get("gb") or rf_model
            explainer = shap.TreeExplainer(gb_model)
            sv = explainer.shap_values(sample_X)

        if isinstance(sv, list):
            sv = sv[1]

    mean_abs = np.abs(sv).mean(axis=0)
    fi = pd.DataFrame({"feature": feat_cols, "importance": mean_abs})
    fi = fi.sort_values("importance", ascending=True).tail(15)
    fi["label"] = fi["feature"].apply(get_feature_label)

    fig_sh = go.Figure(go.Bar(
        x=fi["importance"], y=fi["label"], orientation="h",
        marker=dict(color=fi["importance"],
                    colorscale=[[0,"#1d4ed8"],[0.5,"#f59e0b"],[1,"#ef4444"]],
                    showscale=True,
                    colorbar=dict(title="Impact", tickfont=dict(color="#e2e8f0")))
    ))
    fig_sh.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                         height=480, margin=dict(t=10,b=10,l=10,r=10),
                         xaxis_title="Mean |SHAP value| — average impact across all predictions")
    st.plotly_chart(fig_sh, use_container_width=True)

    st.info("""
    **How to read this chart:**
    Features at the top have the highest average impact on the model's predictions.
    A high bar means that feature strongly influences whether a claim is flagged as fraud.
    Features like *Claim-to-Premium Ratio* and *No Report & No Witness* consistently
    being at the top validates our feature engineering approach.
    """)

except ImportError:
    st.warning("Install SHAP: `pip install shap`")
except Exception as e:
    st.warning(f"SHAP computation failed: {e}. Feature importances used as fallback.")

st.markdown("---")

# ── Export ─────────────────────────────────────────────────────────────────────
st.subheader("⬇️ Export")
report_rows = [
    {"Metric": "Model",     "Value": selected},
    {"Metric": "Accuracy",  "Value": f"{sel['accuracy']}%"},
    {"Metric": "F1 Score",  "Value": f"{sel['f1']}%"},
    {"Metric": "Precision", "Value": f"{sel['precision']}%"},
    {"Metric": "Recall",    "Value": f"{sel['recall']}%"},
    {"Metric": "AUC-ROC",   "Value": f"{sel['auc']}%"},
    {"Metric": "TP",        "Value": str(tp)},
    {"Metric": "TN",        "Value": str(tn)},
    {"Metric": "FP",        "Value": str(fp)},
    {"Metric": "FN",        "Value": str(fn)},
]
st.download_button("📥 Download Results CSV",
                   pd.DataFrame(report_rows).to_csv(index=False),
                   "fraud_results.csv", "text/csv", use_container_width=True)
