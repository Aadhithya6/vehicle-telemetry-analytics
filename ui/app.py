import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Vehicle Telemetry Analytics",
    layout="wide",
)

# ==================================================
# LOAD DATA & MODEL
# ==================================================
df = pd.read_csv("../data/processed/vehicle_telemetry_processed.csv")
model = joblib.load("../models/random_forest_model.pkl")

# ==================================================
# TITLE
# ==================================================
st.title("🚗 Vehicle Telemetry Analytics & Predictive Maintenance System")
st.caption("Fleet-level analytics with explainable ML-based maintenance insights")

st.divider()

# ==================================================
# FLEET KPIs
# ==================================================
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Vehicles", df["vehicle_id"].nunique())
col2.metric("Total Records", len(df))
col3.metric("Failure Rate (%)", round(df["maintenance_required"].mean() * 100, 2))
col4.metric(
    "High Risk Vehicles",
    int(df.groupby("vehicle_id")["maintenance_required"].mean().gt(0.3).sum())
)

st.divider()

# ==================================================
# VEHICLE RISK RANKING
# ==================================================
st.subheader("🚨 Vehicle Risk Ranking (Fleet View)")

risk_table = (
    df.groupby("vehicle_id")
      .agg(
          avg_wear=("wear_index", "mean"),
          avg_engine_temp=("engine_temp_k", "mean"),
          failure_rate=("maintenance_required", "mean")
      )
      .sort_values("failure_rate", ascending=False)
      .reset_index()
)

st.dataframe(risk_table.head(10), use_container_width=True)

st.divider()

# ==================================================
# VEHICLE SELECTION
# ==================================================
st.subheader("🔍 Vehicle-Level Telemetry Analysis")

vehicle_id = st.selectbox(
    "Select Vehicle ID",
    df["vehicle_id"].unique()
)

vehicle_df = df[df["vehicle_id"] == vehicle_id]

# ==================================================
# TELEMETRY CHARTS
# ==================================================
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Engine Temperature (K)**")
    st.line_chart(vehicle_df["engine_temp_k"])

with col2:
    st.markdown("**Engine RPM**")
    st.line_chart(vehicle_df["engine_rpm"])

col3, col4 = st.columns(2)

with col3:
    st.markdown("**Engine Load (Nm)**")
    st.line_chart(vehicle_df["engine_load_nm"])

with col4:
    st.markdown("**Wear Index**")
    st.line_chart(vehicle_df["wear_index"])

st.divider()

# ==================================================
# MAINTENANCE PREDICTION
# ==================================================
st.subheader("🔮 Predictive Maintenance Risk")

latest = vehicle_df.iloc[-1]

features = np.array([[
    latest["ambient_temp_k"],
    latest["engine_temp_k"],
    latest["engine_rpm"],
    latest["engine_load_nm"],
    latest["wear_index"],
    latest["engine_temp_k"] - latest["ambient_temp_k"],
    latest["engine_rpm"] * latest["engine_load_nm"],
    latest["wear_index"] / df["wear_index"].max()
]])

prob = model.predict_proba(features)[0][1]

if prob > 0.7:
    st.error(f"⚠️ HIGH RISK — Maintenance Probability: {prob*100:.1f}%")
elif prob > 0.4:
    st.warning(f"⚠️ MEDIUM RISK — Maintenance Probability: {prob*100:.1f}%")
else:
    st.success(f"✅ LOW RISK — Maintenance Probability: {prob*100:.1f}%")

# ==================================================
# SIMPLE USER EXPLANATION
# ==================================================
st.subheader("📘 What does this mean?")

if prob > 0.7:
    st.write("""
    🔴 This vehicle shows strong indications of potential failure.

    Early inspection is recommended to prevent unexpected breakdown
    and reduce maintenance cost.
    """)
elif prob > 0.4:
    st.write("""
    🟠 The vehicle is operating normally but some signals are trending
    toward abnormal ranges.

    Preventive maintenance planning is advised.
    """)
else:
    st.write("""
    🟢 All monitored telemetry parameters are within safe limits.

    No immediate maintenance is required.
    """)

st.divider()

# ==================================================
# FEATURE-BASED REASONING
# ==================================================
st.subheader("🧩 Why maintenance is likely")

reasons = []

wear_threshold = df["wear_index"].quantile(0.75)
load_threshold = df["engine_load_nm"].quantile(0.75)
temp_diff_threshold = 12
stress_threshold = (df["engine_rpm"] * df["engine_load_nm"]).quantile(0.75)

temp_diff = latest["engine_temp_k"] - latest["ambient_temp_k"]
stress = latest["engine_rpm"] * latest["engine_load_nm"]

if latest["wear_index"] > wear_threshold:
    reasons.append("Component wear is higher than normal, indicating degradation.")

if temp_diff > temp_diff_threshold:
    reasons.append("Engine temperature is significantly higher than ambient temperature, causing thermal stress.")

if latest["engine_load_nm"] > load_threshold:
    reasons.append("Vehicle is operating under high mechanical load.")

if stress > stress_threshold:
    reasons.append("High RPM combined with heavy load increases mechanical strain.")

if not reasons:
    reasons.append("All major telemetry parameters are currently within safe operating limits.")

for i, reason in enumerate(reasons, 1):
    st.write(f"**{i}.** {reason}")

st.divider()

# ==================================================
# AI-STYLE SUMMARY
# ==================================================
st.subheader("🤖 AI Maintenance Summary")

summary_text = f"""
Based on recent telemetry signals, this vehicle has an estimated
maintenance risk of **{prob*100:.1f}%**.

The system analyzed temperature behavior, mechanical load,
operating stress, and component wear to generate this insight.

This helps fleet teams take early action, improve safety,
and minimize unexpected downtime.
"""

st.info(summary_text)

st.divider()

# ==================================================
# FOOTER
# ==================================================
st.caption("Built using Vehicle Telemetry Analytics, Feature Engineering & Explainable Machine Learning")
