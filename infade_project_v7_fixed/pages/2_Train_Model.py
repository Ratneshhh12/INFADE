"""
2_Train_Model.py  —  Model Training Page
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils import load_data, train_models, model_exists

st.set_page_config(page_title="Train | FraudGuard", page_icon="🤖", layout="wide")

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
.model-info {
    background: #1e293b; border: 1px solid #334155; border-radius: 14px;
    padding: 20px 24px; margin-bottom: 16px;
}
.model-info h4 { color: #f1f5f9; font-size: 1rem; margin: 0 0 8px; }
.model-info p  { color: #94a3b8; font-size: 0.86rem; line-height: 1.6; margin: 0; }
.winner-card {
    background: linear-gradient(135deg,#052e16,#14532d);
    border: 1px solid #22c55e; border-radius: 14px; padding: 20px 24px;
}
.winner-card h3 { color: #4ade80; margin: 0 0 6px; }
.winner-card p  { color: #86efac; margin: 0; font-size: 0.9rem; }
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
    st.markdown("**⚙️ Training Settings**")
    model_choice = st.selectbox("Algorithm", [
        "Voting Ensemble","Gradient Boosting","Random Forest","Logistic Regression"
    ], help="Voting Ensemble = best accuracy (recommended)")
    st.markdown("**Hyperparameters**")
    n_est   = st.slider("n_estimators",  50, 300, 100, 10)
    max_d   = st.slider("max_depth",      2,  10,   5,  1)
    lr      = st.slider("learning_rate (GB)", 0.01, 0.5, 0.1, 0.01)
    smote   = st.toggle("Apply SMOTE Balancing", value=True)
    if smote:
        st.success("✅ SMOTE will balance classes")
    else:
        st.warning("⚠️ Imbalanced training — lower recall expected")

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🤖 Model Training")
st.markdown("Configure your model on the left, then click **Train**. All 4 models are evaluated and compared.")

# ── Model description ──────────────────────────────────────────────────────────
descs = {
    "Logistic Regression": (
        "📐 Logistic Regression — Baseline",
        "A simple linear classifier. Fast and interpretable. Good baseline but misses "
        "complex non-linear fraud patterns. Lowest expected accuracy."
    ),
    "Random Forest": (
        "🌲 Random Forest — Strong Performer",
        "An ensemble of decision trees voting together. Handles non-linearity, robust to outliers, "
        "great with imbalanced data. Typically 85–92% accuracy on fraud detection."
    ),
    "Gradient Boosting": (
        "⚡ Gradient Boosting — High Accuracy",
        "Sklearn's GradientBoostingClassifier. Sequentially corrects its own errors — "
        "each tree fixes the residual errors of the last. Excellent for tabular fraud detection, "
        "typically 95–99% accuracy on this dataset."
    ),
    "Voting Ensemble": (
        "🏆 Voting Ensemble — Best Choice",
        "Combines Logistic Regression + Random Forest + Gradient Boosting using soft voting "
        "(RF and XGB weighted 2x). The majority decision reduces overfitting and gives "
        "the most stable, reliable predictions. Recommended for production use."
    ),
}
title, desc = descs[model_choice]
st.markdown(f"""
<div class="model-info">
<h4>{title}</h4>
<p>{desc}</p>
</div>""", unsafe_allow_html=True)

# ── Train button ───────────────────────────────────────────────────────────────
train_clicked = st.button("🚀  Train All Models & Compare", type="primary",
                           use_container_width=True)

if train_clicked:
    try:
        df = load_data()
    except FileNotFoundError as e:
        st.error(str(e)); st.stop()

    bar     = st.progress(0)
    status  = st.empty()

    steps = [
        (8,  "📂 Loading dataset..."),
        (18, "🔧 Engineering features (claim ratio, late-night flag, mismatch)..."),
        (30, "⚖️  Applying SMOTE oversampling..." if smote else "✂️  Splitting train/test sets..."),
        (42, "📐 Training Logistic Regression..."),
        (58, "🌲 Training Random Forest..."),
        (72, "⚡ Training Gradient Boosting..."),
        (84, "🏆 Building Voting Ensemble..."),
        (93, "📊 Evaluating all models on test set..."),
        (100,"💾 Saving best model and preprocessor..."),
    ]
    for pct, msg in steps:
        bar.progress(pct, text=msg)
        time.sleep(0.25)

    results, selected = train_models(
        df, model_choice=model_choice,
        n_estimators=n_est, max_depth=max_d,
        learning_rate=lr, apply_smote=smote
    )
    bar.empty()
    status.success(f"✅ Training complete! **{selected}** saved as active model.")
    st.session_state["trained"] = True

# ── Show results if model exists ───────────────────────────────────────────────
import joblib
RESULTS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "saved_models","results.pkl")

if os.path.exists(RESULTS_PATH):
    data     = joblib.load(RESULTS_PATH)
    results  = data["results"]
    selected = data["selected"]

    st.markdown("---")
    st.subheader("📊 All Models — Performance Comparison")

    best = max(results, key=lambda k: results[k]["f1"])

    # Table
    rows = []
    for name, m in results.items():
        rows.append({
            "Model"    : ("🏆 " if name == best else "   ") + name,
            "Accuracy" : f"{m['accuracy']}%",
            "F1 Score" : f"{m['f1']}%",
            "Precision": f"{m['precision']}%",
            "Recall"   : f"{m['recall']}%",
            "AUC-ROC"  : f"{m['auc']}%",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Metrics for selected model
    st.markdown(f"#### Active Model: **{selected}**")
    sel = results[selected]
    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("Accuracy",  f"{sel['accuracy']}%")
    m2.metric("F1 Score",  f"{sel['f1']}%",
              help="Harmonic mean of precision & recall — best single metric for fraud")
    m3.metric("Precision", f"{sel['precision']}%",
              help="Of claims flagged as fraud, how many actually are?")
    m4.metric("Recall",    f"{sel['recall']}%",
              help="Of all real fraud cases, how many did we catch?")
    m5.metric("AUC-ROC",   f"{sel['auc']}%",
              help="Overall discrimination ability (100% = perfect)")

    # Bar chart
    st.markdown("---")
    st.subheader("📈 F1 Score Comparison")
    names  = list(results.keys())
    f1s    = [results[n]["f1"] for n in names]
    colors = ["#22c55e" if n == best else "#3b82f6" for n in names]
    fig = go.Figure(go.Bar(x=names, y=f1s, marker_color=colors,
                           text=[f"{v}%" for v in f1s], textposition="outside"))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#e2e8f0", height=320,
                      yaxis=dict(range=[0,110], title="F1 Score (%)"),
                      margin=dict(t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)

    # ROC curves
    st.subheader("📉 ROC Curves")
    pal = {"Logistic Regression":"#60a5fa","Random Forest":"#34d399",
           "Gradient Boosting":"#f59e0b","Voting Ensemble":"#f87171"}
    fig_r = go.Figure()
    for name, m in results.items():
        fig_r.add_trace(go.Scatter(
            x=m["fpr"], y=m["tpr"], name=f"{name} (AUC={m['auc']}%)",
            line=dict(color=pal.get(name,"#aaa"), width=3 if name==selected else 1.5)
        ))
    fig_r.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Random",
                               line=dict(dash="dash",color="#475569",width=1)))
    fig_r.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e8f0", height=380,
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                        margin=dict(t=10,b=10))
    st.plotly_chart(fig_r, use_container_width=True)

    # Classification report
    with st.expander("📋 Full Classification Report"):
        st.code(sel["report"])

    st.success("✅ Model ready — go to **Predict Claim** to test it!")

else:
    st.info("👆 Configure settings on the left and click **Train All Models** to begin.")
