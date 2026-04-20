import streamlit as st
import joblib
import os
import subprocess
import pandas as pd
import numpy as np

st.set_page_config(page_title="Cab Fare Dashboard", layout="wide")

MODEL_PATH = "outputs/cab_fare_model.pkl"

# Load or train model
def load_model():
    if not os.path.exists(MODEL_PATH):
        subprocess.run(["python", "main.py"], check=True)
    return joblib.load(MODEL_PATH)

model = load_model()

# Load dataset for KPIs
@st.cache_data
def load_data():
    path = "data/nyc_tlc_yellow_2024_01.csv"
    if os.path.exists(path):
        df = pd.read_csv(path, nrows=50000)
        df = df[['trip_distance', 'fare_amount']].dropna()
        df = df[(df['trip_distance'] > 0) & (df['fare_amount'] > 0)]
        return df
    return None

df = load_data()

# ===== UI STYLE =====
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.main {
    background: linear-gradient(135deg, #0e1117, #1c1f26);
}

/* Glass Card */
.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 15px;
    backdrop-filter: blur(10px);
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    margin-bottom: 20px;
}

/* KPI */
.kpi {
    font-size: 30px;
    font-weight: bold;
    color: #00f5d4;
}

/* Titles */
.title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    color: white;
}

.subtitle {
    text-align: center;
    color: #aaa;
    margin-bottom: 30px;
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #00f5d4, #00bbf9);
    color: black;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ===== HEADER =====
st.markdown('<div class="title">Cab Fare Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Smart fare insights powered by Machine Learning</div>', unsafe_allow_html=True)

# ===== KPI SECTION =====
col1, col2, col3 = st.columns(3)

if df is not None:
    avg_fare = df['fare_amount'].mean()
    max_fare = df['fare_amount'].max()
    min_fare = df['fare_amount'].min()
else:
    avg_fare = max_fare = min_fare = 0

with col1:
    st.markdown(f"""
    <div class="card">
        <div>Average Fare</div>
        <div class="kpi">${avg_fare:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="card">
        <div>Maximum Fare</div>
        <div class="kpi">${max_fare:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="card">
        <div>Minimum Fare</div>
        <div class="kpi">${min_fare:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

# ===== INPUT SECTION =====
st.markdown("### Fare Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    distance = st.number_input("Distance (miles)", 0.1, 50.0, 2.0)

with col2:
    hour = st.slider("Pickup Hour", 0, 23, 10)

with col3:
    day = st.selectbox("Day", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

day_map = {"Mon":0,"Tue":1,"Wed":2,"Thu":3,"Fri":4,"Sat":5,"Sun":6}
day_num = day_map[day]

# ===== PREDICTION =====
if st.button("Predict Fare"):
    features = np.array([[distance, hour, day_num]])
    pred = model.predict(features)

    st.markdown(f"""
    <div class="card" style="text-align:center;">
        <div style="font-size:20px;">Estimated Fare</div>
        <div class="kpi">${pred[0]:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

# ===== CHARTS =====
st.markdown("### Insights")

col1, col2 = st.columns(2)

with col1:
    if os.path.exists("outputs/fare_vs_distance.png"):
        st.image("outputs/fare_vs_distance.png")

with col2:
    if os.path.exists("outputs/avg_fare_by_hour.png"):
        st.image("outputs/avg_fare_by_hour.png")

if os.path.exists("outputs/correlation_heatmap.png"):
    st.image("outputs/correlation_heatmap.png")

# ===== FOOTER =====
st.markdown("""
<div style='text-align:center; color:#777; margin-top:40px;'>
Cab Fare Prediction Dashboard • Machine Learning Project
</div>
""", unsafe_allow_html=True)