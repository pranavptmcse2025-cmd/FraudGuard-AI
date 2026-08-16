import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide"
)

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.error("🔒 Login Required")
    st.stop()

st.title("🛡️ FraudGuard AI Dashboard")
st.markdown("### AI Powered Financial Fraud Detection System")
st.markdown("---")

history_file = "history/predictions.csv"

if os.path.exists(history_file):

    history = pd.read_csv(history_file)

    total = len(history)

    approve = len(history[history["Decision"]=="APPROVE"])

    review = len(history[history["Decision"]=="REVIEW"])

    block = len(history[history["Decision"]=="BLOCK"])

else:

    total = approve = review = block = 0

c1,c2,c3,c4 = st.columns(4)

c1.metric("Transactions",total)

c2.metric("Approved",approve)

c3.metric("Review",review)

c4.metric("Blocked",block)

st.markdown("---")

chart = pd.DataFrame({
    "Decision":["APPROVE","REVIEW","BLOCK"],
    "Count":[approve,review,block]
})

fig = px.bar(
    chart,
    x="Decision",
    y="Count",
    title="Fraud Detection Summary",
    text="Count"
)

st.plotly_chart(fig,use_container_width=True)

st.markdown("---")

st.subheader("Latest Transactions")

if os.path.exists(history_file):

    st.dataframe(
        history.tail(10),
        use_container_width=True
    )

else:

    st.info("No transactions available.")