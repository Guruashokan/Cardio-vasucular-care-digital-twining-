# src/simulation/simulate_stream.py
import time
import random
import requests
import numpy as np
import pandas as pd
import os
from datetime import datetime

API_URL = "http://127.0.0.1:5000/infer"
HEALTH_URL = "http://127.0.0.1:5000/health"

# Path for CSV log file
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
LOG_FILE = os.path.join(DATA_DIR, "live_readings.csv")
os.makedirs(DATA_DIR, exist_ok=True)

def generate_ecg_waveform(length=256, hr=75, noise_level=0.02):
    """Generate a synthetic ECG waveform using sine + spikes."""
    t = np.linspace(0, 1, length)
    base_wave = np.sin(2 * np.pi * 5 * t)
    for i in range(0, length, int(length / 5)):
        if i + 2 < length:
            base_wave[i:i+2] += np.array([1.5, -0.5])
    noise = np.random.normal(0, noise_level, length)
    return (base_wave + noise).tolist()

def generate_reading(pid="P001"):
    hr = random.randint(55, 120)
    bp_sys = random.randint(110, 160)
    bp_dia = random.randint(70, 100)
    spo2 = random.randint(88, 99)
    age = random.randint(25, 80)
    sex = random.choice([0, 1])
    cholesterol = random.randint(150, 280)
    ecg = generate_ecg_waveform(length=256, hr=hr, noise_level=0.02)

    return {
        "patient_id": pid,
        "timestamp": datetime.utcnow().isoformat(),
        "heart_rate": hr,
        "bp_sys": bp_sys,
        "bp_dia": bp_dia,
        "spo2": spo2,
        "age": age,
        "sex": sex,
        "cholesterol": cholesterol,
        "ecg_snippet": ecg
    }

def wait_for_api():
    print("🔍 Checking Flask backend availability...")
    for _ in range(10):
        try:
            r = requests.get(HEALTH_URL, timeout=3)
            if r.status_code == 200:
                print("✅ Flask API reachable!\n")
                return True
        except:
            pass
        print("⏳ Waiting for Flask API to start...")
        time.sleep(2)
    print("❌ Could not connect to Flask API. Please start it first (python src/api/app.py)")
    return False

def log_to_csv(entry: dict):
    """Append each API result to live_readings.csv."""
    df = pd.DataFrame([entry])
    header = not os.path.exists(LOG_FILE)
    df.to_csv(LOG_FILE, mode="a", header=header, index=False)

def stream_data(patients=["P001", "P002"], delay=3):
    print("\n🚀 Starting ECG + Vitals Live Simulation")
    print("📡 Sending data every", delay, "seconds")
    print("💡 Make sure Flask API is running at:", API_URL)
    print("------------------------------------------------------\n")

    if not wait_for_api():
        return

    while True:
        for pid in patients:
            data = generate_reading(pid)
            try:
                response = requests.post(API_URL, json=data, timeout=5)
                if response.status_code == 200:
                    result = response.json()
                    alerts = ", ".join(result.get("alerts", [])) or "None"
                    blockage_info = result.get("blockage_info", {})
                    desc = blockage_info.get("description", "No blockage data")

                    # Print to console
                    print(f"Patient: {pid}")
                    print(f"  HR: {data['heart_rate']} bpm | BP: {data['bp_sys']}/{data['bp_dia']} mmHg | SpO₂: {data['spo2']}%")
                    print(f"  Risk: {result.get('final_risk_label', result.get('rf_risk_label', 'N/A'))}")
                    print(f"  Alerts: {alerts}")
                    print(f"  {desc}")
                    print("------------------------------------------------------\n")

                    # Log to CSV
                    log_entry = {
                        "timestamp": data["timestamp"],
                        "patient_id": pid,
                        "heart_rate": data["heart_rate"],
                        "bp_sys": data["bp_sys"],
                        "bp_dia": data["bp_dia"],
                        "spo2": data["spo2"],
                        "age": data["age"],
                        "sex": data["sex"],
                        "cholesterol": data["cholesterol"],
                        "risk_label": result.get("final_risk_label"),
                        "alerts": alerts,
                        "blockage_description": desc
                    }
                    log_to_csv(log_entry)

                else:
                    print(f"❌ API returned {response.status_code}: {response.text}")
            except Exception as e:
                print("⚠️ Error connecting to API:", e)
        time.sleep(delay)

# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
if __name__ == "__main__":
    try:
        stream_data()
    except KeyboardInterrupt:
        print("\n🛑 Simulation stopped by user.")
