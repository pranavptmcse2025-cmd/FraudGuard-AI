import streamlit as st

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------
# Session State
# -----------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# -----------------------
# Main Page
# -----------------------
st.title("🛡️ FraudGuard AI")

if st.session_state.logged_in:

    st.success("✅ Login Successful")

    st.write(
        """
Welcome to FraudGuard AI

Use the navigation menu on the left to access:

• Home

• Predict

• Analytics

• Batch Prediction

• About
"""
    )

    if st.sidebar.button("🚪 Logout"):

        st.session_state.logged_in = False
        st.rerun()

else:

    st.warning("🔐 Please login using the Login page from the sidebar.")

    st.info("Open **0_Login** from the sidebar to continue.")