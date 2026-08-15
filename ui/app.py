import streamlit as st
import plotly.graph_objects as go
import os, sys
import random
import pandas as pd
import numpy as np
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.config import DATA_PATH

st.set_page_config(page_title="AI Churn Predictor", page_icon="⚡", layout="wide")

try:
    with open("ui/style.css") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
except:
    pass

# --- IN-MEMORY TRAINING & INFERENCE ENGINE (No .pkl files needed!) ---
@st.cache_resource
def load_trained_engine():
    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found at {DATA_PATH}. Please upload the CSV to your GitHub 'data/' folder!")
        st.stop()
        
    df = pd.read_csv(DATA_PATH)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    df.drop('customerID', axis=1, inplace=True)

    le = LabelEncoder()
    df['Churn'] = le.fit_transform(df['Churn'])

    categorical_cols = df.select_dtypes(include=['object']).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    X = df.drop('Churn', axis=1)
    y = df['Churn']
    feature_cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    # Train XGBoost directly in memory
    model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss')
    model.fit(X_train_smote, y_train_smote)
    
    explainer = shap.TreeExplainer(model)
    return model, scaler, feature_cols, explainer

with st.spinner("🚀 Bootstrapping ML Pipeline & Training XGBoost in Cloud Memory..."):
    model, scaler, feature_cols, explainer = load_trained_engine()

def predict_churn(user_inputs):
    input_data = {col: 0 for col in feature_cols}
    input_data['tenure'] = user_inputs['tenure']
    input_data['MonthlyCharges'] = user_inputs['monthly_charges']
    input_data['TotalCharges'] = user_inputs['tenure'] * user_inputs['monthly_charges']
    
    for key, val in user_inputs.items():
        if f"{key}_{val}" in input_data:
            input_data[f"{key}_{val}"] = 1

    df_pred = pd.DataFrame([input_data])
    scaled_df = scaler.transform(df_pred)

    prob = model.predict_proba(scaled_df)[0][1]
    prediction = "High Churn Risk" if prob >= 0.5 else "Low Churn Risk"

    shap_values = explainer.shap_values(scaled_df)
    feature_impacts = np.abs(shap_values[0])
    top_indices = np.argsort(feature_impacts)[::-1]
    
    top_factors = []
    for idx in top_indices:
        clean_name = feature_cols[idx].split('_')[0].replace('MonthlyCharges', 'Monthly Charges')
        if clean_name not in top_factors:
            top_factors.append(clean_name)
        if len(top_factors) == 3:
            break

    return prob, prediction, top_factors

# --- SIDEBAR: FEATURE INPUTS ---
st.sidebar.title("⚙️ Input Feature Space")
st.sidebar.markdown("Adjust independent variables to observe inference.")

if st.sidebar.button("🎲 Generate Random Vector", type="primary", use_container_width=True):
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

prob, prediction, factors = predict_churn(inputs)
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
    st.plotly_chart(fig, use_container_width=True)

st.markdown("### 🔍 Feature Importance (Local Interpretability)")
st.info(f"**SHAP Analysis:** The model's vector calculation was primarily influenced by **{factors[0]}**, with secondary weights applied to **{factors[1]}** and **{factors[2]}**.")