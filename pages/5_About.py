import streamlit as st

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.error("🔒 Login Required")

    st.info("Please login first.")

    st.stop()

st.set_page_config(page_title="About", page_icon="ℹ️")

st.title("ℹ️ About FraudGuard AI")

st.markdown("---")

st.header("📌 Project Overview")

st.write("""
FraudGuard AI is an Artificial Intelligence-based financial fraud detection
system developed to identify fraudulent credit card transactions in real time.

The system combines supervised and unsupervised machine learning techniques
to improve fraud detection accuracy and provide explainable results.
""")

st.markdown("---")

st.header("🎯 Objectives")

st.markdown("""
- Detect fraudulent transactions accurately
- Assign a Risk Score (0–1000)
- Detect anomalies using Isolation Forest
- Provide Explainable AI (XAI)
- Support real-time and batch predictions
- Assist financial institutions in fraud prevention
""")

st.markdown("---")

st.header("🛠️ Technologies Used")

col1, col2 = st.columns(2)

with col1:
    st.info("""
Programming

• Python

• Streamlit

• Pandas

• NumPy
""")

with col2:
    st.info("""
Machine Learning

• Scikit-Learn

• Random Forest

• Isolation Forest

• StandardScaler
""")

st.markdown("---")

st.header("📊 Dataset")

st.write("""
Dataset : Credit Card Fraud Detection Dataset

Total Transactions : 284,807

Fraud Transactions : 492

Legitimate Transactions : 284,315

Features Used :

• V1–V28

• Amount
""")

st.markdown("---")

st.header("🤖 Machine Learning Models")

st.success("""
Random Forest Classifier

• Fraud Classification

• Fraud Probability Prediction

Isolation Forest

• Anomaly Detection

StandardScaler

• Feature Scaling
""")

st.markdown("---")

st.header("📈 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "99.9%")
col2.metric("ROC-AUC", "0.984")
col3.metric("Precision", "0.67")
col4.metric("Recall", "0.85")

st.markdown("---")

st.header("👨‍💻 Developed By")

st.write("""
Project : FraudGuard AI

Department : Computer Science & Engineering

Academic Year : 2026

Project Type : PBL (Project Based Learning)
""")

st.markdown("---")

st.success("FraudGuard AI successfully integrates Machine Learning and Explainable AI for real-time fraud detection.")