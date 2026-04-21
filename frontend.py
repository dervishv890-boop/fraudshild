import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="FraudShield Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium Design ---
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
        font-family: 'Inter', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #E0E0E0;
        font-weight: 600;
        letter-spacing: -0.5px;
    }

    /* Gradient Text */
    .gradient-text {
        background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0px;
    }
    
    /* Subtitle */
    .subtitle {
        color: #9CA3AF;
        font-size: 1.1rem;
        margin-top: -10px;
        margin-bottom: 30px;
    }

    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #1F2937;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        border: 1px solid #374151;
        transition: transform 0.2s ease-in-out;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        border-color: #4F46E5;
    }

    /* Buttons */
    .stButton > button, .stFormSubmitButton > button {
        background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 0 15px rgba(124, 58, 237, 0.5);
    }
</style>
""", unsafe_allow_html=True)

# Generate mock historical data for dashboard
@st.cache_data
def get_mock_data():
    np.random.seed(42)
    n = 1000
    dates = pd.date_range(start="2026-04-01", periods=n, freq="D")
    df = pd.DataFrame({
        "Date": np.random.choice(dates, n),
        "Amount": np.random.lognormal(mean=3, sigma=1, size=n),
        "Category": np.random.randint(0, 10, size=n),
        "Is_Fraud": np.random.choice([0, 1], size=n, p=[0.95, 0.05])
    })
    df["Amount"] = df["Amount"].round(2)
    # Increase amount for fraud to make better charts
    df.loc[df["Is_Fraud"] == 1, "Amount"] = df.loc[df["Is_Fraud"] == 1, "Amount"] * 5
    return df

API_URL = "http://localhost:8000/predict"

# --- Sidebar ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2889/2889676.png", width=60)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Real-time Detection"])

if page == "Dashboard":
    st.markdown('<div class="gradient-text">FraudShield Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Real-time macro analytics and transaction monitoring</div>', unsafe_allow_html=True)
    
    # Load mock data
    df = get_mock_data()
    total_tx = len(df)
    total_fraud = df["Is_Fraud"].sum()
    fraud_rate = (total_fraud / total_tx) * 100
    avg_amt = df["Amount"].mean()
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Total Transactions", value=f"{total_tx:,}", delta="+12% this week")
    with col2:
        st.metric(label="Fraudulent Activity", value=f"{total_fraud:,}", delta="-2% this week", delta_color="inverse")
    with col3:
        st.metric(label="Fraud Rate", value=f"{fraud_rate:.2f}%", delta="-0.1%", delta_color="inverse")
    with col4:
        st.metric(label="Avg Transaction", value=f"${avg_amt:.2f}", delta="+$1.20")
    
    st.divider()
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Transaction Volatility (Last 30 Days)")
        daily_tx = df.groupby("Date").size().reset_index(name="Count")
        fig1 = px.line(daily_tx.tail(30), x="Date", y="Count", 
                       template="plotly_dark", color_discrete_sequence=["#4F46E5"])
        fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", 
                           margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig1, use_container_width=True)
        
    with col2:
        st.markdown("### Fraud by Amount Bracket")
        bins = [0, 50, 100, 500, 1000, 5000]
        labels = ['0-50', '50-100', '100-500', '500-1000', '1000+']
        df['Amt_Bracket'] = pd.cut(df['Amount'], bins=bins, labels=labels)
        fraud_bracket = df[df['Is_Fraud'] == 1].groupby('Amt_Bracket').size().reset_index(name='Count')
        fig2 = px.bar(fraud_bracket, x="Amt_Bracket", y="Count", 
                      template="plotly_dark", color="Count", color_continuous_scale="reds")
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig2, use_container_width=True)

elif page == "Real-time Detection":
    st.markdown('<div class="gradient-text">Real-time Fraud Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Evaluate isolated transactions using our ML model</div>', unsafe_allow_html=True)
    
    with st.form("prediction_form"):
        st.markdown("### Transaction Details")
        st.markdown("Fill in the fields below to determine fraud probability.")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            cc_num = st.number_input("Credit Card Number", value=1234567890123456, format="%d", step=1)
            category = st.number_input("Category Code", value=1, min_value=0, step=1)
            zip_code = st.number_input("Zip Code", value=10001, min_value=0, step=1)
        with col2:
            amt = st.number_input("Amount ($)", value=250.00, format="%.2f", step=10.0)
            gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male (0)" if x==0 else "Female (1)")
            states = st.number_input("State Code", value=5, min_value=0, step=1)
        with col3:
            minutes_trans = st.number_input("Minutes Since Last Transaction", value=10.5, format="%.2f", step=1.0)
            
        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.form_submit_button("Analyze Transaction")
        
    if submit:
        with st.spinner("Analyzing parameters through Neural Trees..."):
            time.sleep(1) # Simulated delay for dramatic effect
            
            payload = {
                "cc_num": cc_num,
                "category": category,
                "amt": amt,
                "gender": gender,
                "zip": zip_code,
                "states": states,
                "minutes_trans": minutes_trans
            }
            
            try:
                response = requests.post(API_URL, json=payload)
                if response.status_code == 200:
                    result = response.json()
                    prob = result["fraud_probability"] * 100
                    
                    if result["prediction"] == 1:
                        st.error(f"🚨 FRAUD DETECTED: {prob:.1f}% Probability")
                    else:
                        st.success(f"✅ LEGITIMATE: Only {prob:.1f}% Probability of fraud")
                        st.balloons()
                        
                    # Show gauge chart
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = prob,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Fraud Risk Level"},
                        gauge = {
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "white"},
                            'steps' : [
                                {'range': [0, 30], 'color': "rgba(34, 197, 94, 0.8)"},
                                {'range': [30, 70], 'color': "rgba(234, 179, 8, 0.8)"},
                                {'range': [70, 100], 'color': "rgba(239, 68, 68, 0.8)"}],
                            'threshold' : {'line': {'color': "white", 'width': 4}, 'thickness': 0.75, 'value': prob}
                        }
                    ))
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300, margin=dict(l=20, r=20, t=50, b=20))
                    st.plotly_chart(fig, use_container_width=True)
                    
                else:
                    st.error(f"Error from API: {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("Error: Could not connect to API. Please ensure the FastAPI backend is running.")
