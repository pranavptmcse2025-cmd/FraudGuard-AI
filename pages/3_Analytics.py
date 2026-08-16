import streamlit as st
from PIL import Image
import os

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.error("🔒 Login Required")

    st.info("Please login first.")

    st.stop()

st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")

st.title("📊 FraudGuard AI - Analytics Dashboard")

st.markdown("---")

st.header("📈 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("ROC-AUC", "0.9840")
col2.metric("Precision", "0.67")
col3.metric("Recall", "0.85")
col4.metric("F1 Score", "0.75")

st.markdown("---")

st.header("📋 Classification Report")

st.code("""
              precision    recall  f1-score   support

Legitimate       1.00      1.00      1.00     56864
Fraud            0.67      0.85      0.75        98

accuracy                           1.00     56962
macro avg       0.83      0.92      0.87     56962
weighted avg    1.00      1.00      1.00     56962
""")

st.markdown("---")

st.header("📊 Confusion Matrix")

confusion_path = "assets/confusion_matrix.png"

if os.path.exists(confusion_path):
    image = Image.open(confusion_path)
    st.image(image, use_container_width=True)
else:
    st.warning("confusion_matrix.png not found inside assets folder.")

st.markdown("---")

st.header("📈 ROC Curve")

roc_path = "assets/roc_curve.png"

if os.path.exists(roc_path):
    image = Image.open(roc_path)
    st.image(image, use_container_width=True)
else:
    st.warning("roc_curve.png not found inside assets folder.")

st.markdown("---")

st.header("⭐ Feature Importance")

feature_path = "assets/feature_importance.png"

if os.path.exists(feature_path):
    image = Image.open(feature_path)
    st.image(image, use_container_width=True)
else:
    st.warning("feature_importance.png not found inside assets folder.")

st.markdown("---")

st.header("📊 Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.success("""
Dataset Statistics

• Total Transactions : 284,807

• Legitimate : 284,315

• Fraud : 492

• Features : 30
""")

with col2:
    st.info("""
Models Used

✔ Random Forest

✔ Isolation Forest

✔ StandardScaler

✔ Explainable AI
""")

st.markdown("---")

st.header("🎯 Fraud Detection Workflow")

st.code("""
Transaction
      │
      ▼
Data Preprocessing
      │
      ▼
StandardScaler
      │
      ▼
Random Forest
      │
      ▼
Isolation Forest
      │
      ▼
Risk Score (0–1000)
      │
      ▼
Decision Engine
(APPROVE / REVIEW / BLOCK)
      │
      ▼
Explainable AI (XAI)
""")

st.markdown("---")

st.success("Analytics Dashboard Loaded Successfully ✅")