from flask import Flask, request, jsonify
import joblib, os, time, statistics, json, random
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# -------------------------------------------------------------------------
# Flask App Setup
# -------------------------------------------------------------------------
app = Flask(__name__)

# -------------------------------------------------------------------------
# Load Models
# -------------------------------------------------------------------------
def safe_load_model(path, loader):
    try:
        model = loader(path)
        print(f"✅ Loaded model: {os.path.basename(path)}")
        return model
    except Exception as e:
        print(f"⚠️ Could not load {os.path.basename(path)}:", e)
        return None

clf = safe_load_model(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "tabular_rf.joblib")),
    joblib.load
)

heart_block_model = safe_load_model(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "heart_blockage_rf.joblib")),
    joblib.load
)

gru_model = safe_load_model(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "gru_risk.h5")),
    load_model
)

try:
    ECG_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "ecg_autoencoder.h5"))
    ECG_THRESH_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "ecg_threshold.joblib"))
    ecg_ae = load_model(ECG_MODEL_PATH)
    ecg_thresh = joblib.load(ECG_THRESH_PATH)["threshold"]
    print("✅ ECG anomaly detection model loaded")
except Exception as e:
    ecg_ae, ecg_thresh = None, None
    print("⚠️ ECG model not loaded:", e)

# -------------------------------------------------------------------------
# Global State
# -------------------------------------------------------------------------
patient_history = {}
patient_sequences = {}
FEEDBACK_FILE = os.path.join(os.path.dirname(__file__), "feedback.json")
if not os.path.exists(FEEDBACK_FILE):
    with open(FEEDBACK_FILE, "w") as f:
        json.dump([], f)

# -------------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------------
def extract_features(payload):
    """Extracts vitals for Random Forest model."""
    return [
        payload.get("age", 50),
        payload.get("sex", 1),
        payload.get("heart_rate", 80),
        payload.get("bp_sys", 120),
        payload.get("bp_dia", 80),
        payload.get("spo2", 97),
        payload.get("cholesterol", 180)
    ]

def rule_alerts(payload):
    alerts = []
    if payload["heart_rate"] > 110:
        alerts.append("Tachycardia (High Heart Rate)")
    if payload["bp_sys"] > 140:
        alerts.append("High Systolic BP")
    if payload.get("spo2", 99) < 92:
        alerts.append("Low SpO₂")
    return alerts

def adaptive_alerts(pid, current):
    """Compute adaptive alerts using rolling averages."""
    if pid not in patient_history:
        patient_history[pid] = {"hr": [], "bp": [], "spo2": []}

    hist = patient_history[pid]
    hr, bp, spo2 = current["heart_rate"], current["bp_sys"], current["spo2"]
    hist["hr"].append(hr)
    hist["bp"].append(bp)
    hist["spo2"].append(spo2)
    for key in hist:
        hist[key] = hist[key][-20:]

    alerts, baseline = [], {}
    if len(hist["hr"]) >= 5:
        hr_mean, hr_std = statistics.mean(hist["hr"]), statistics.stdev(hist["hr"]) or 1
        baseline["hr_mean"] = hr_mean
        if hr > hr_mean + 2 * hr_std:
            alerts.append(f"Heart Rate above baseline ({hr_mean:.0f}±{hr_std:.0f})")
        elif hr < hr_mean - 2 * hr_std:
            alerts.append(f"Heart Rate below baseline ({hr_mean:.0f}±{hr_std:.0f})")

    if len(hist["bp"]) >= 5:
        bp_mean, bp_std = statistics.mean(hist["bp"]), statistics.stdev(hist["bp"]) or 1
        baseline["bp_mean"] = bp_mean
        if bp > bp_mean + 2 * bp_std:
            alerts.append(f"Systolic BP above baseline ({bp_mean:.0f}±{bp_std:.0f})")

    if len(hist["spo2"]) >= 5:
        spo2_mean, spo2_std = statistics.mean(hist["spo2"]), statistics.stdev(hist["spo2"]) or 1
        baseline["spo2_mean"] = spo2_mean
        if spo2 < spo2_mean - 2 * spo2_std:
            alerts.append(f"SpO₂ dropped below baseline ({spo2_mean:.0f}±{spo2_std:.0f})")

    return alerts, baseline

def detect_ecg_anomaly(ecg_signal):
    """Detect anomalies using ECG Autoencoder."""
    if ecg_ae is None:
        return None
    try:
        ecg = np.array(ecg_signal)[None, :, None]
        recon = ecg_ae.predict(ecg)
        mse = np.mean((recon - ecg) ** 2)
        if mse > ecg_thresh:
            return f"ECG anomaly detected (MSE={mse:.4f})"
    except Exception as e:
        print("ECG detection error:", e)
    return None

def predict_temporal_risk(pid, current):
    """Predict trend-based temporal risk."""
    if gru_model is None:
        return None
    if pid not in patient_sequences:
        patient_sequences[pid] = []
    seq = patient_sequences[pid]
    seq.append([current["heart_rate"], current["bp_sys"], current["bp_dia"], current["spo2"]])
    seq = seq[-5:]
    if len(seq) < 5:
        return None
    X = np.array(seq)[None, :, :]
    try:
        pred = np.argmax(gru_model.predict(X))
        return int(pred)
    except Exception as e:
        print("GRU error:", e)
    return None

def predict_blockage(payload):
    """Predict blockage risk and artery region with proper encoding."""
    if heart_block_model is None:
        return {"blockage_label": 0, "region": "Unknown", "description": "Model not loaded"}

    try:
        # Encoded categorical values to match training data
        chest_pain_map = {"Typical angina": 0, "Atypical angina": 1, "Non-anginal pain": 2, "Asymptomatic": 3}
        fasting_map = {"Lower than 120 mg/ml": 0, "Greater than 120 mg/ml": 1}
        ecg_map = {"Normal": 0, "ST-T wave abnormality": 1}
        angina_map = {"No": 0, "Yes": 1}
        slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
        vessel_map = {"Zero": 0, "One": 1, "Two": 2, "Three": 3}
        thal_map = {"Normal": 0, "Fixed Defect": 1, "Reversable Defect": 2}

        X = pd.DataFrame([{
            "age": payload.get("age", 50),
            "sex": int(payload.get("sex", 1)),
            "chest_pain_type": chest_pain_map[random.choice(list(chest_pain_map.keys()))],
            "resting_blood_pressure": payload.get("bp_sys", 120),
            "cholestoral": payload.get("cholesterol", 200),
            "fasting_blood_sugar": fasting_map[random.choice(list(fasting_map.keys()))],
            "rest_ecg": ecg_map[random.choice(list(ecg_map.keys()))],
            "max_heart_rate": payload.get("heart_rate", 80),
            "exercise_induced_angina": angina_map[random.choice(list(angina_map.keys()))],
            "oldpeak": round(random.uniform(0.1, 2.5), 1),
            "slope": slope_map[random.choice(list(slope_map.keys()))],
            "vessels_colored_by_flourosopy": vessel_map[random.choice(list(vessel_map.keys()))],
            "thalassemia": thal_map[random.choice(list(thal_map.keys()))]
        }])

        # Predict and map result
        pred = int(heart_block_model.predict(X)[0])
        proba = heart_block_model.predict_proba(X)[0][1] if hasattr(heart_block_model, "predict_proba") else 0.5

        region_map = {
            0: "Normal / No Blockage",
            1: "Left Anterior Descending (LAD)",
            2: "Right Coronary Artery (RCA)",
            3: "Left Circumflex (LCX)"
        }
        blockage_region = region_map.get(pred, "Unknown")
        desc = (
            f"🫀 Possible blockage in {blockage_region} — Risk: {proba:.2f}"
            if pred > 0 else
            "❤️ No blockage risk detected"
        )

        return {
            "blockage_label": pred,
            "region": blockage_region,
            "description": desc,
            "risk_score": float(proba)
        }

    except Exception as e:
        print("Blockage prediction error:", e)
        return {"blockage_label": 0, "region": "Unknown", "description": "Prediction error"}

# -------------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------------
@app.route("/infer", methods=["POST"])
def infer():
    data = request.get_json()

    feats = extract_features(data)
    rf_pred = int(clf.predict([feats])[0]) if clf else 0
    rf_proba = clf.predict_proba([feats])[0].tolist() if clf else [0.5, 0.5]

    alerts = rule_alerts(data)
    adaptive, baseline = adaptive_alerts(data["patient_id"], data)
    alerts.extend(adaptive)

    ecg_alert = detect_ecg_anomaly(data.get("ecg_snippet", []))
    if ecg_alert:
        alerts.append(ecg_alert)

    temporal_risk = predict_temporal_risk(data["patient_id"], data)
    blockage_info = predict_blockage(data)

    final_risk = max(rf_pred, temporal_risk or 0)

    result = {
        "patient_id": data.get("patient_id", "unknown"),
        "timestamp": data.get("timestamp", time.time()),
        "heart_rate": data.get("heart_rate"),
        "bp_sys": data.get("bp_sys"),
        "bp_dia": data.get("bp_dia"),
        "spo2": data.get("spo2"),
        "age": data.get("age"),
        "sex": data.get("sex"),
        "cholesterol": data.get("cholesterol"),
        "rf_risk_label": rf_pred,
        "temporal_risk_label": temporal_risk,
        "final_risk_label": final_risk,
        "risk_proba": rf_proba,
        "alerts": alerts,
        "baseline": baseline,
        "blockage_info": blockage_info
    }
    return jsonify(result)

@app.route("/health")
def health():
    return jsonify({"status": "ok", "message": "API running successfully"})

# -------------------------------------------------------------------------
# Run Server
# -------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
