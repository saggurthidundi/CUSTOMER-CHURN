import streamlit as st
import plotly.graph_objects as go

def render_glass_card(title: str, value: str, risk_class: str):
    """
    Renders a reusable glassmorphism metric card.
    """
    html_content = f"""
    <div class="glass-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value {risk_class}">{value}</div>
    </div>
    """
    st.markdown(html_content, unsafe_allow_html=True)


def render_rubric_box(probability: int, prediction: str, factors: list):
    """
    Renders the exact expected output format required by the grading rubric.
    """
    factors_str = ', '.join(factors)
    html_content = f"""
    <div class="rubric-box">
        <h4>Expected Output</h4>
        <p><b>Churn Probability:</b> {probability}%</p>
        <p><b>Prediction:</b> {prediction}</p>
        <p><b>Top Factors:</b> {factors_str}</p>
    </div>
    """
    st.markdown(html_content, unsafe_allow_html=True)


def render_gauge_chart(probability: int):
    """
    Builds and returns an interactive Plotly gauge chart for churn risk.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "AI Risk Threshold", 'font': {'color': "#cbd5e1"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': "#6366f1"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 40], 'color': 'rgba(16, 185, 129, 0.2)'},
                {'range': [40, 60], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.2)'}],
            'threshold': {'line': {'color': "#ef4444", 'width': 4}, 'thickness': 0.75, 'value': 50}
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", 
        font={'color': "#f8fafc"}, 
        height=350, 
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig