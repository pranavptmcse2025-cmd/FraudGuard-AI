import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fraud Prediction",
    page_icon="🔍",
    layout="wide"
)


# =========================================================
# LOGIN CHECK
# =========================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.error("🔒 Login Required")
    st.info("Please login first.")

    st.stop()


# =========================================================
# TITLE
# =========================================================

st.title("🔍 Fraud Prediction")

st.write(
    "Upload a transaction dataset to detect fraudulent "
    "transactions using Random Forest and Isolation Forest."
)

st.markdown("---")


# =========================================================
# LOAD MODELS
# =========================================================

try:

    rf_model = joblib.load(
        "models/rf_fraud_model.pkl"
    )

    scaler = joblib.load(
        "models/scaler.pkl"
    )

    iso_model = joblib.load(
        "models/iso_forest.pkl"
    )

    risk_thresholds = joblib.load(
        "models/risk_thresholds.pkl"
    )

except Exception as e:

    st.error("❌ Required model files could not be loaded.")

    st.code(str(e))

    st.stop()


# =========================================================
# LOAD CALIBRATED THRESHOLDS
# =========================================================

review_threshold = risk_thresholds[
    "review_threshold"
]

block_threshold = risk_thresholds[
    "block_threshold"
]


# =========================================================
# DISPLAY THRESHOLDS
# =========================================================

with st.expander("⚙️ Model Decision Thresholds"):

    st.write(
        f"🟢 APPROVE: Fraud probability < "
        f"`{review_threshold:.3f}`"
    )

    st.write(
        f"🟠 REVIEW: `{review_threshold:.3f}` "
        f"to < `{block_threshold:.3f}`"
    )

    st.write(
        f"🔴 BLOCK: Fraud probability >= "
        f"`{block_threshold:.3f}`"
    )


# =========================================================
# FILE UPLOAD
# =========================================================

st.subheader("📂 Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)


# =========================================================
# WAIT FOR FILE
# =========================================================

if uploaded_file is None:

    st.info(
        "Upload a CSV file containing V1-V28 and Amount "
        "to start prediction."
    )

    st.stop()


# =========================================================
# READ DATASET
# =========================================================

try:

    df = pd.read_csv(uploaded_file)

except Exception as e:

    st.error("❌ Could not read the CSV file.")

    st.code(str(e))

    st.stop()


# =========================================================
# SHOW DATASET
# =========================================================

st.subheader("📊 Uploaded Dataset")

st.write(
    f"Rows: **{len(df):,}**"
)

st.write(
    f"Columns: **{len(df.columns)}**"
)

st.dataframe(
    df.head(10),
    use_container_width=True
)


# =========================================================
# REQUIRED FEATURES
# =========================================================

feature_columns = [
    f"V{i}"
    for i in range(1, 29)
] + ["Amount"]


# =========================================================
# CHECK FEATURES
# =========================================================

missing_columns = [
    column
    for column in feature_columns
    if column not in df.columns
]


if missing_columns:

    st.error(
        "❌ Required columns are missing."
    )

    st.write(
        "Missing columns:"
    )

    st.code(
        ", ".join(missing_columns)
    )

    st.info(
        "Your CSV must contain V1-V28 and Amount."
    )

    st.stop()


# =========================================================
# PREPARE FEATURES
# =========================================================

X = df[
    feature_columns
].copy()


# =========================================================
# CONVERT TO NUMERIC
# =========================================================

for column in feature_columns:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )


# =========================================================
# CHECK INVALID VALUES
# =========================================================

invalid_rows = X.isna().any(axis=1).sum()


if invalid_rows > 0:

    st.warning(
        f"⚠️ {invalid_rows} rows contain invalid "
        f"or missing values."
    )

    st.info(
        "These rows will be filled using 0."
    )

    X = X.fillna(0)


# =========================================================
# PREDICT BUTTON
# =========================================================

st.markdown("---")

predict_button = st.button(
    "🚀 Predict Dataset",
    type="primary",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    with st.spinner(
        "Analyzing transactions..."
    ):

        # -------------------------------------------------
        # SCALE DATA
        # -------------------------------------------------

        X_scaled = scaler.transform(X)


        # -------------------------------------------------
        # RANDOM FOREST
        # -------------------------------------------------

        probabilities = (
            rf_model
            .predict_proba(X_scaled)[:, 1]
        )


        # -------------------------------------------------
        # ISOLATION FOREST
        # -------------------------------------------------

        anomalies = (
            iso_model
            .predict(X_scaled)
        )


        # -------------------------------------------------
        # RISK SCORE
        # -------------------------------------------------

        risk_scores = (
            probabilities * 1000
        ).astype(int)


        # -------------------------------------------------
        # DECISION ENGINE
        # -------------------------------------------------

        decisions = []

        for probability in probabilities:

            if probability < review_threshold:

                decisions.append(
                    "APPROVE"
                )

            elif probability < block_threshold:

                decisions.append(
                    "REVIEW"
                )

            else:

                decisions.append(
                    "BLOCK"
                )


        # -------------------------------------------------
        # RESULT DATAFRAME
        # -------------------------------------------------

        results = df.copy()

        results[
            "Fraud Probability"
        ] = np.round(
            probabilities,
            4
        )

        results[
            "Risk Score"
        ] = risk_scores

        results[
            "Decision"
        ] = decisions

        results[
            "Anomaly"
        ] = np.where(
            anomalies == -1,
            "YES",
            "NO"
        )


        # -------------------------------------------------
        # SAVE RESULTS IN SESSION
        # -------------------------------------------------

        st.session_state[
            "prediction_results"
        ] = results


# =========================================================
# DISPLAY RESULTS
# =========================================================

if "prediction_results" in st.session_state:

    results = st.session_state[
        "prediction_results"
    ]


    # =====================================================
    # SUMMARY
    # =====================================================

    st.markdown("---")

    st.subheader(
        "📊 Prediction Summary"
    )


    total_transactions = len(results)

    approved_count = (
        results["Decision"]
        .eq("APPROVE")
        .sum()
    )

    review_count = (
        results["Decision"]
        .eq("REVIEW")
        .sum()
    )

    blocked_count = (
        results["Decision"]
        .eq("BLOCK")
        .sum()
    )

    anomaly_count = (
        results["Anomaly"]
        .eq("YES")
        .sum()
    )


    # =====================================================
    # METRICS
    # =====================================================

    c1, c2, c3, c4, c5 = st.columns(5)


    c1.metric(
        "Transactions",
        f"{total_transactions:,}"
    )


    c2.metric(
        "🟢 Approved",
        f"{approved_count:,}"
    )


    c3.metric(
        "🟠 Review",
        f"{review_count:,}"
    )


    c4.metric(
        "🔴 Blocked",
        f"{blocked_count:,}"
    )


    c5.metric(
        "⚠️ Anomalies",
        f"{anomaly_count:,}"
    )


    # =====================================================
    # DECISION DISTRIBUTION
    # =====================================================

    st.markdown("---")

    st.subheader(
        "📈 Decision Distribution"
    )


    decision_summary = pd.DataFrame({
        "Decision": [
            "APPROVE",
            "REVIEW",
            "BLOCK"
        ],

        "Count": [
            approved_count,
            review_count,
            blocked_count
        ]
    })


    st.bar_chart(
        decision_summary.set_index(
            "Decision"
        )
    )


    # =====================================================
    # ANOMALY INFORMATION
    # =====================================================

    st.markdown("---")

    st.subheader(
        "⚠️ Anomaly Detection"
    )


    if anomaly_count > 0:

        st.warning(
            f"Isolation Forest detected "
            f"**{anomaly_count:,} anomalous transactions**."
        )

    else:

        st.success(
            "No anomalous transactions detected."
        )


    # =====================================================
    # BLOCKED TRANSACTIONS
    # =====================================================

    st.markdown("---")

    st.subheader(
        "🔴 Blocked Transactions"
    )


    blocked_results = results[
        results["Decision"] == "BLOCK"
    ]


    if len(blocked_results) > 0:

        st.error(
            f"{len(blocked_results):,} "
            "transactions require blocking."
        )

        st.dataframe(
            blocked_results,
            use_container_width=True
        )

    else:

        st.info(
            "No transactions were classified as BLOCK."
        )


    # =====================================================
    # REVIEW TRANSACTIONS
    # =====================================================

    st.markdown("---")

    st.subheader(
        "🟠 Transactions Requiring Review"
    )


    review_results = results[
        results["Decision"] == "REVIEW"
    ]


    if len(review_results) > 0:

        st.dataframe(
            review_results,
            use_container_width=True
        )

    else:

        st.success(
            "No transactions require manual review."
        )


    # =====================================================
    # ALL RESULTS
    # =====================================================

    st.markdown("---")

    st.subheader(
        "📋 Complete Prediction Results"
    )


    st.dataframe(
        results,
        use_container_width=True,
        height=500
    )


    # =====================================================
    # SAVE HISTORY
    # =====================================================

    os.makedirs(
        "history",
        exist_ok=True
    )


    history_file = (
        "history/predictions.csv"
    )


    history_data = pd.DataFrame({

        "Timestamp": [
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        ] * len(results),

        "Risk Score":
            results["Risk Score"],

        "Fraud Probability":
            results["Fraud Probability"],

        "Decision":
            results["Decision"],

        "Anomaly":
            results["Anomaly"],

        "Amount":
            results["Amount"]

    })


    # -----------------------------------------------------
    # WRITE HISTORY
    # -----------------------------------------------------

    file_exists = os.path.exists(
        history_file
    )


    history_data.to_csv(
        history_file,
        mode="a",
        header=not file_exists,
        index=False
    )


    # =====================================================
    # DOWNLOAD RESULTS
    # =====================================================

    st.markdown("---")

    st.subheader(
        "💾 Export Results"
    )


    csv_data = results.to_csv(
        index=False
    )


    st.download_button(
        label="⬇️ Download Prediction Results",
        data=csv_data,
        file_name="fraud_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )