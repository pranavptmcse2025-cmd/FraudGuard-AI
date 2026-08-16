
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    ConfusionMatrixDisplay
)

import warnings

warnings.filterwarnings("ignore")

# ==============================
# PROJECT PATHS
# ==============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ==============================
# LOAD DATASET
# ==============================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset loaded successfully!")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

# Rename target column
if "Class" in df.columns:
    df = df.rename(columns={"Class": "is_fraud"})

# ==============================
# PREPARE DATA
# ==============================

X = df.drop(columns=["Time", "is_fraud"], errors="ignore")
y = df["is_fraud"]

print("\nFeature columns:")
print(list(X.columns))

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# FEATURE SCALING
# ==============================

print("\nScaling features...")

scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X.columns
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X.columns
)

# ==============================
# RANDOM FOREST MODEL
# ==============================

print("\nTraining Random Forest Classifier...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

rf_model.fit(X_train_scaled, y_train)

# ==============================
# ISOLATION FOREST
# ==============================

print("Training Isolation Forest Anomaly Detection...")

iso_forest = IsolationForest(
    contamination=0.0017,
    random_state=42,
    n_jobs=-1
)

iso_forest.fit(X_train_scaled)

# ==============================
# EVALUATION
# ==============================

print("\n" + "=" * 60)
print("          FRAUDGUARD AI MODEL PERFORMANCE")
print("=" * 60)

predictions = rf_model.predict(X_test_scaled)

probabilities = rf_model.predict_proba(X_test_scaled)[:, 1]
# ==============================
# CONFUSION MATRIX PLOT
# ==============================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Legitimate", "Fraud"],
    values_format="d"
)

plt.title("FraudGuard AI - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.show()
# ==============================
# ROC CURVE
# ==============================

fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("FraudGuard AI - ROC Curve")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        BASE_DIR,
        "roc_curve.png"
    ),
    dpi=300
)

plt.show()

print(classification_report(
    y_test,
    predictions,
    target_names=["Legitimate", "Fraud"]
))

roc_auc = roc_auc_score(y_test, probabilities)

print(f"ROC-AUC Score: {roc_auc:.4f}")
# ============================
# FEATURE IMPORTANCE PLOT
# ============================

feature_names = list(X.columns)

importances = rf_model.feature_importances_

indices = importances.argsort()[::-1]

plt.figure(figsize=(12,6))

plt.bar(
    range(len(importances)),
    importances[indices]
)

plt.xticks(
    range(len(importances)),
    [feature_names[i] for i in indices],
    rotation=90
)

plt.title("FraudGuard AI - Feature Importance")

plt.tight_layout()

os.makedirs("assets", exist_ok=True)

plt.savefig(
    "assets/feature_importance.png",
    dpi=300
)

plt.show()

# ==============================
# SAVE MODELS
# ==============================

print("\nSaving trained models...")

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    rf_model,
    os.path.join(MODEL_DIR, "rf_fraud_model.pkl")
)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)

joblib.dump(
    iso_forest,
    os.path.join(MODEL_DIR, "iso_forest.pkl")
)

print("\n" + "=" * 60)
print("      MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nSaved files:")
print("models/rf_fraud_model.pkl")
print("models/scaler.pkl")
print("models/iso_forest.pkl")