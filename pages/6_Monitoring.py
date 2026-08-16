import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="Monitoring",
    page_icon="📈",
    layout="wide"
)

st.title("📈 FraudGuard AI Monitoring Dashboard")

history_file = "history/predictions.csv"

# Check if history exists
if not os.path.exists(history_file):
    st.warning("No prediction history found.")
    st.stop()

history = pd.read_csv(history_file)

if history.empty:
    st.warning("Prediction history is empty.")
    st.stop()

st.markdown("---")

# ===========================
# Metrics
# ===========================

total_transactions = len(history)

approved = len(history[history["Decision"] == "APPROVE"])

review = len(history[history["Decision"] == "REVIEW"])

blocked = len(history[history["Decision"] == "BLOCK"])

avg_risk = history["Risk Score"].mean()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Transactions", total_transactions)

col2.metric("Approved", approved)

col3.metric("Review", review)

col4.metric("Blocked", blocked)

col5.metric("Average Risk", f"{avg_risk:.0f}")

st.markdown("---")

# ===========================
# Pie Chart
# ===========================

risk_df = pd.DataFrame({
    "Decision": ["APPROVE", "REVIEW", "BLOCK"],
    "Count": [approved, review, blocked]
})

fig = px.pie(
    risk_df,
    names="Decision",
    values="Count",
    title="Decision Distribution"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ===========================
# Risk Score Chart
# ===========================

fig2 = px.line(
    history,
    y="Risk Score",
    title="Risk Score Trend"
)

st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# ===========================
# Recent Transactions
# ===========================

st.subheader("Recent Predictions")

st.dataframe(
    history.tail(20),
    use_container_width=True
)