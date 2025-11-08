# src/models/retrain_with_feedback.py
"""
Retrain RandomForest using feedback.json corrections.

Behavior:
- Loads data/sample_tabular.csv
- Loads src/api/feedback.json entries
- For each feedback entry with patient_id and true_label: find recent rows for that patient and
  update their label to true_label (simple policy: update last N rows)
- Retrain RandomForest and save model to models/tabular_rf.joblib
- Backup previous model to models/backups/tabular_rf_YYYYmmdd_HHMMSS.joblib
"""

import os, json, time, shutil
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_CSV = os.path.join(ROOT, "data", "sample_tabular.csv")
FEEDBACK_FILE = os.path.join(ROOT, "src", "api", "feedback.json")
MODEL_DIR = os.path.join(ROOT, "models")
MODEL_FILE = os.path.join(MODEL_DIR, "tabular_rf.joblib")
BACKUP_DIR = os.path.join(MODEL_DIR, "backups")
os.makedirs(BACKUP_DIR, exist_ok=True)

# Settings: how many recent rows for the patient to relabel per feedback entry
ROWS_TO_UPDATE_PER_FEEDBACK = 10

def load_feedback():
    if not os.path.exists(FEEDBACK_FILE):
        print("No feedback file found:", FEEDBACK_FILE)
        return []
    with open(FEEDBACK_FILE, "r") as f:
        try:
            data = json.load(f)
        except Exception:
            print("feedback.json parse error; using empty list")
            data = []
    return data

def backup_existing_model():
    if os.path.exists(MODEL_FILE):
        ts = time.strftime("%Y%m%d_%H%M%S")
        dst = os.path.join(BACKUP_DIR, f"tabular_rf_{ts}.joblib")
        shutil.copy2(MODEL_FILE, dst)
        print("Backed up previous model to", dst)

def apply_feedback_to_df(df, feedback_list):
    # Work on a copy
    df2 = df.copy()
    for f in feedback_list:
        pid = f.get("patient_id")
        true_label = f.get("true_label")
        if pid is None or true_label is None:
            continue
        # find rows for this patient sorted by timestamp if present, else last rows
        patient_rows = df2[df2["patient_id"] == pid]
        if patient_rows.empty:
            continue
        # choose last N rows for update
        idxs = patient_rows.tail(ROWS_TO_UPDATE_PER_FEEDBACK).index
        df2.loc[idxs, "label"] = int(true_label)
        print(f"Updated {len(idxs)} rows for {pid} -> label {true_label}")
    return df2

def train_and_save(df):
    features = ["age","sex","heart_rate","bp_sys","bp_dia","spo2","cholesterol"]
    X = df[features]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print("Classification report after retrain:")
    print(classification_report(y_test, preds))
    print("Accuracy:", accuracy_score(y_test, preds))
    joblib.dump(clf, MODEL_FILE)
    print("Saved new model to", MODEL_FILE)

def main():
    print("Loading dataset:", DATA_CSV)
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(DATA_CSV)
    df = pd.read_csv(DATA_CSV)
    feedbacks = load_feedback()
    if not feedbacks:
        print("No feedback entries to apply. Exiting.")
        return
    backup_existing_model()
    df_updated = apply_feedback_to_df(df, feedbacks)
    train_and_save(df_updated)
    print("Retrain complete.")

if __name__ == "__main__":
    main()
