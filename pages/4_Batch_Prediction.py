import streamlit as st
import pandas as pd
import joblib


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.error("🔒 Login Required")

    st.info("Please login first.")

    st.stop()

st.set_page_config(page_title="Batch Prediction", page_icon="📁")

st.title("📁 Batch Fraud Prediction")

st.write("Upload a CSV file to predict fraud for multiple transactions.")

# Load models
rf_model = joblib.load("models/rf_fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")
iso_model = joblib.load("models/iso_forest.pkl")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    if st.button("Run Batch Prediction"):

        try:
            # Check required columns
            required = [f"V{i}" for i in range(1,29)] + ["Amount"]

            if not all(col in df.columns for col in required):
                st.error("CSV must contain columns: V1-V28 and Amount")
                st.stop()

            X = df[required]

            X_scaled = scaler.transform(X)

            probability = rf_model.predict_proba(X_scaled)[:,1]

            prediction = rf_model.predict(X_scaled)

            anomaly = iso_model.predict(X_scaled)

            risk_score = (probability * 1000).astype(int)

            decision = []

            for score in risk_score:

                if score < 300:
                    decision.append("APPROVE")

                elif score < 700:
                    decision.append("REVIEW")

                else:
                    decision.append("BLOCK")

            df["Fraud Probability"] = probability
            df["Risk Score"] = risk_score
            df["Prediction"] = prediction
            df["Decision"] = decision
            df["Anomaly"] = anomaly

            st.success("Prediction Completed Successfully!")

            st.subheader("Prediction Results")
            st.dataframe(df)

            st.markdown("---")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Transactions", len(df))

            with col2:
                st.metric("Frauds", int((prediction == 1).sum()))

            with col3:
                st.metric("Legitimate", int((prediction == 0).sum()))

            csv = df.to_csv(index=False)

            st.download_button(
                "⬇ Download Results",
                csv,
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Error: {e}")