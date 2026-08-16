import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Fraud Prediction", page_icon="💳")

st.title("💳 Fraud Prediction")

st.write("Enter transaction details to predict fraud.")

# Load models
rf_model = joblib.load("models/rf_fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")
iso_model = joblib.load("models/iso_forest.pkl")

st.subheader("Transaction Features")

feature_names = [f"V{i}" for i in range(1, 29)] + ["Amount"]

values = []

for feature in feature_names[:-1]:
    values.append(
        st.number_input(feature, value=0.0, format="%.4f")
    )

amount = st.number_input(
    "Amount",
    min_value=0.0,
    value=100.0
)

values.append(amount)

if st.button("Predict Fraud"):

    input_df = pd.DataFrame([values], columns=feature_names)

    scaled = scaler.transform(input_df)

    probability = rf_model.predict_proba(scaled)[0][1]

    anomaly = iso_model.predict(scaled)[0]

    risk_score = int(probability * 1000)

    if risk_score < 300:
        decision = "APPROVE"
    elif risk_score < 700:
        decision = "REVIEW"
    else:
        decision = "BLOCK"

    st.success("Prediction Complete")

    st.metric("Fraud Probability", f"{probability:.4f}")

    st.metric("Risk Score", risk_score)

    st.metric("Decision", decision)

    st.metric(
        "Anomaly",
        "YES" if anomaly == -1 else "NO"
    )