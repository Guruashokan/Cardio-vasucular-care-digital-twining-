# src/models/get_feature_importance.py
import joblib

# Load the trained model
model = joblib.load("models/tabular_rf.joblib")

# Define the feature names in the same order used for training
features = ["age", "sex", "heart_rate", "bp_sys", "bp_dia", "spo2", "cholesterol"]

# Extract feature importances
importances = model.feature_importances_

# Display feature importance values
for f, imp in zip(features, importances):
    print(f"{f:15} -> {imp:.4f}")
