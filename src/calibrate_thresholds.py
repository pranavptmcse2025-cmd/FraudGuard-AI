import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


# =========================================================
# LOAD DATASET
# =========================================================

DATA_FILE = "data/creditcard.csv"

df = pd.read_csv(DATA_FILE)

print("Dataset loaded:", df.shape)


# =========================================================
# FEATURES
# =========================================================

feature_columns = [
    f"V{i}"
    for i in range(1, 29)
] + ["Amount"]

X = df[feature_columns]

y = df["Class"]


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =========================================================
# SCALING
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_val_scaled = scaler.transform(
    X_val
)


# =========================================================
# RANDOM FOREST
# =========================================================

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf_model.fit(
    X_train_scaled,
    y_train
)


# =========================================================
# VALIDATION PROBABILITIES
# =========================================================

val_probability = rf_model.predict_proba(
    X_val_scaled
)[:, 1]


# =========================================================
# FIND BEST BLOCK THRESHOLD
# =========================================================

thresholds = np.arange(
    0.05,
    0.96,
    0.01
)

best_threshold = 0.50
best_f1 = 0


for threshold in thresholds:

    prediction = (
        val_probability >= threshold
    ).astype(int)

    f1 = f1_score(
        y_val,
        prediction,
        zero_division=0
    )

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold


# =========================================================
# FIND REVIEW THRESHOLD
# =========================================================

# We use a lower threshold so uncertain transactions
# can go to REVIEW instead of immediately being approved.

review_threshold = max(
    0.05,
    best_threshold * 0.50
)


# =========================================================
# VALIDATION RESULTS
# =========================================================

final_prediction = (
    val_probability >= best_threshold
).astype(int)


precision = precision_score(
    y_val,
    final_prediction,
    zero_division=0
)

recall = recall_score(
    y_val,
    final_prediction,
    zero_division=0
)

f1 = f1_score(
    y_val,
    final_prediction,
    zero_division=0
)


# =========================================================
# PRINT RESULTS
# =========================================================

print("\n====================================")
print("FRAUD THRESHOLD CALIBRATION")
print("====================================")

print(
    f"Review threshold : {review_threshold:.3f}"
)

print(
    f"Block threshold  : {best_threshold:.3f}"
)

print(
    f"Validation Precision : {precision:.4f}"
)

print(
    f"Validation Recall    : {recall:.4f}"
)

print(
    f"Validation F1        : {f1:.4f}"
)


# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(
    rf_model,
    "models/rf_fraud_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)


# =========================================================
# SAVE THRESHOLDS
# =========================================================

thresholds_data = {

    "review_threshold":
        float(review_threshold),

    "block_threshold":
        float(best_threshold)

}


joblib.dump(
    thresholds_data,
    "models/risk_thresholds.pkl"
)


print("\n====================================")
print("FILES SAVED")
print("====================================")

print(
    "models/rf_fraud_model.pkl"
)

print(
    "models/scaler.pkl"
)

print(
    "models/risk_thresholds.pkl"
)

print("\nCalibration completed successfully.")