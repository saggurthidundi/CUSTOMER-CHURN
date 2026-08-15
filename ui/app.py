import streamlit as st
import plotly.graph_objects as go
import os, sys
import random

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.inference import InferenceEngine
from src.train import run_training_pipeline
from src.config import MODEL_PATH, SCALER_PATH

st.set_page_config(page_title="AI Churn Predictor", page_icon="⚡", layout="wide")

try:
    with open("ui/style.css") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
except:
    pass

# --- AUTO-TRAIN ON DEPLOYMENT CHECK ---
if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    st.warning("⚠️ First-time deployment detected. Initializing automated ML pipeline...")
    with st.spinner("⚙️ Training XGBoost model and applying SMOTE in the cloud environment... Please wait."):
        try:
            run_training_pipeline()
            st.success("✅ Model successfully trained and deployed!")
        except Exception as e:
            st.error(f"❌ Training failed: {e}")
            st.stop()

@st.cache_resource
def load_engine():
    return InferenceEngine()

engine = load_engine()

# --- SIDEBAR: FEATURE INPUTS ---
st.sidebar.title("⚙️ Input Feature Space")
st.sidebar.markdown("Adjust independent variables to observe inference.")

if st.sidebar.button("🎲 Generate Random Vector", type="primary", width="stretch"):
    st.session_state.tenure = random.randint(1, 120)
    st.session_state.monthly = round(random.uniform(18.0, 115.0), 2)
else:
    if 'tenure' not in st.session_state:
        st.session_state.tenure = 120  
    if 'monthly' not in st.session_state:
        st.session_state.monthly = 20.0  

st.sidebar.markdown("---")

tenure = st.sidebar.slider("Tenure (Months)", 0, 120, st.session_state.tenure)
monthly_charges = st.sidebar.number_input("Monthly Charges ($)", 15.0, 120.0, st.session_state.monthly)

st.sidebar.markdown("**📝 Contract Type**")
contract = st.sidebar.radio("Contract", ["Two year", "One year", "Month-to-month"], label_visibility="collapsed")

st.sidebar.markdown("**🌐 Internet Service**")
internet = st.sidebar.radio("Internet", ["No", "DSL", "Fiber optic"], label_visibility="collapsed")

st.sidebar.markdown("**🛠️ Tech Support**")
tech_support = st.sidebar.radio("Tech Support", ["No internet service", "Yes", "No"], label_visibility="collapsed")

st.title("⚡ Predictive Analytics: Churn Inference Engine")
st.markdown("Utilizing an optimized XGBoost algorithm with SHAP (SHapley Additive exPlanations) for local interpretability.")
st.markdown("---")

inputs = {
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "Contract": contract,
    "InternetService": internet,
    "TechSupport": tech_support
}

prob, prediction, factors = engine.predict_churn(inputs)
prob_percent = int(prob * 100)
risk_class = "risk-high" if prob_percent >= 50 else "risk-low"

col1, col2 = st.columns([1, 1.2])

with col1:
    st.markdown(f"""
    <div style="display: flex; flex-direction: column; justify-content: center; height: 100%;">
        <div class="glass-card">
            <div class="metric-title">Model Confidence (P)</div>
            <div class="metric-value {risk_class}">{prob_percent}%</div>
            <div style="color: #94a3b8; margin-top: 15px; font-size: 1.1rem;">
                Classification Decision: <b>{prediction}</b>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = prob_percent,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Decision Boundary Meter", 'font': {'color': "#cbd5e1"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': "#6366f1"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 40], 'color': 'rgba(16, 185, 129, 0.2)'},
                {'range': [40, 60], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.2)'}],
            'threshold': {'line': {'color': '#ef4444', 'width': 4}, 'thickness': 0.75, 'value': 50}
        }
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "#f8fafc"}, height=350, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, width="stretch")

st.markdown("### 🔍 Feature Importance (Local Interpretability)")
st.info(f"**SHAP Analysis:** The model's vector calculation was primarily influenced by **{factors[0]}**, with secondary weights applied to **{factors[1]}** and **{factors[2]}**.")