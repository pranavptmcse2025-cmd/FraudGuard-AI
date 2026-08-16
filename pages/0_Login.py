import streamlit as st

st.set_page_config(page_title="FraudGuard AI Login", page_icon="🔐")

# -------------------------
# Initialize Session State
# -------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# -------------------------
# Already Logged In
# -------------------------
if st.session_state.logged_in:
    st.success("✅ You are already logged in.")
    st.info("Use the sidebar to navigate through the application.")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

# -------------------------
# Login Screen
# -------------------------
else:

    st.title("🔐 FraudGuard AI")

    st.subheader("Secure Login")

    username = st.text_input("Username")

    password = st.text_input(
        "Password",
        type="password"
    )

    if st.button("Login"):

        if username == "admin" and password == "admin123":

            st.session_state.logged_in = True

            st.success("Login Successful!")

            st.rerun()

        else:

            st.error("Invalid Username or Password")