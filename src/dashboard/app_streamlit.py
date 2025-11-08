# ---------------- Part 1/4 ----------------
# src/dashboard/app_streamlit.py
"""
Adaptive Cardiology Care — Part 1/4
Contains:
- imports and dependencies
- constants, directories
- security helpers (Fernet + bcrypt)
- user DB load/save
- encrypted patient CSV storage helpers
- electromechanical simulation helper
- model init/load + FEATURES
- basic recommender function
"""

import sys
import os
import json
import time
import pathlib
import tempfile
import asyncio
import logging
from datetime import datetime
from io import BytesIO

# Third-party
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# BLE (optional)
try:
    from bleak import BleakClient, BleakScanner
    BLE_AVAILABLE = True
except Exception:
    BLE_AVAILABLE = False

# Ensure requests available (used later)
try:
    import requests
except Exception:
    requests = None

# ML & persistence
import joblib
from sklearn.ensemble import RandomForestClassifier

# Images & PDF (used later)
from PIL import Image, ImageEnhance, ImageDraw
from fpdf import FPDF

# Security
import bcrypt
from cryptography.fernet import Fernet

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AdaptiveCardio")

# ---------------- Paths & constants ----------------
# ROOT: two levels up from this file (project root) if possible
_THIS_FILE = pathlib.Path(__file__).resolve()
ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else pathlib.Path.cwd()

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
REPORTS_DIR = ROOT / "reports"
PATIENT_RECORDS_DIR = ROOT / "patient_records"

USER_DB_PATH = ROOT / "users_db.json"
FERNET_KEY_PATH = ROOT / "fernet.key"
MODEL_PATH = MODELS_DIR / "tabular_rf.joblib"
HEART_IMG_PATH = ASSETS_DIR / "heart.jpg"

for p in [DATA_DIR, MODELS_DIR, ASSETS_DIR, REPORTS_DIR, PATIENT_RECORDS_DIR]:
    os.makedirs(p, exist_ok=True)

HR_CHAR_UUID = "00002a37-0000-1000-8000-00805f9b34fb"

# ---------------- Security helpers ----------------
def ensure_fernet_key():
    """
    Create/load a Fernet key at FERNET_KEY_PATH.
    """
    try:
        if not FERNET_KEY_PATH.exists():
            key = Fernet.generate_key()
            with open(FERNET_KEY_PATH, "wb") as f:
                f.write(key)
        with open(FERNET_KEY_PATH, "rb") as f:
            return f.read()
    except Exception as e:
        logger.warning(f"Fernet key ensure failed: {e}")
        # fallback to in-memory key (not persisted)
        return Fernet.generate_key()

FERNET_KEY = ensure_fernet_key()
fernet = Fernet(FERNET_KEY)

def encrypt_bytes(b: bytes) -> bytes:
    return fernet.encrypt(b)

def decrypt_bytes(b: bytes) -> bytes:
    return fernet.decrypt(b)

def hash_password(password: str) -> str:
    """
    Return hashed password (utf-8 decoded) for JSON storage.
    """
    h = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
    return h.decode("utf-8")

def check_password(password: str, hashed_str: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), hashed_str.encode("utf-8"))
    except Exception:
        return False

# ---------------- User DB ----------------
def load_user_db():
    if not USER_DB_PATH.exists():
        with open(USER_DB_PATH, "w") as f:
            json.dump({}, f)
    try:
        with open(USER_DB_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"load_user_db failed: {e}")
        return {}

def save_user_db(db):
    try:
        with open(USER_DB_PATH, "w") as f:
            json.dump(db, f, indent=2)
    except Exception as e:
        logger.warning(f"save_user_db failed: {e}")

# migrate plain password -> password_hashed (best-effort)
def migrate_user_db_if_needed():
    db = load_user_db()
    changed = False
    for k, v in list(db.items()):
        if isinstance(v, dict) and "password" in v and "password_hashed" not in v:
            try:
                v["password_hashed"] = hash_password(v["password"])
                del v["password"]
                db[k] = v
                changed = True
            except Exception:
                pass
    if changed:
        save_user_db(db)
        logger.info("User DB migrated to hashed passwords.")

migrate_user_db_if_needed()
user_db = load_user_db()

# ---------------- Patient file persistence (encrypted CSV) ----------------
def patient_file_path(username: str) -> pathlib.Path:
    return PATIENT_RECORDS_DIR / f"{username}_data.enc"

def ensure_patient_file(username: str) -> pathlib.Path:
    path = patient_file_path(username)
    if not path.exists():
        df = pd.DataFrame(columns=[
            "timestamp","heart_rate","bp_sys","bp_dia","spo2","risk","age","sex","cholesterol"
        ])
        try:
            enc = encrypt_bytes(df.to_csv(index=False).encode("utf-8"))
            with open(path, "wb") as f:
                f.write(enc)
        except Exception as e:
            logger.warning(f"Could not create patient file {path}: {e}")
    return path

def save_patient_df_encrypted(username: str, df: pd.DataFrame):
    path = ensure_patient_file(username)
    try:
        csvb = df.to_csv(index=False).encode("utf-8")
        enc = encrypt_bytes(csvb)
        with open(path, "wb") as f:
            f.write(enc)
    except Exception as e:
        logger.warning(f"save_patient_df_encrypted failed for {username}: {e}")

def load_patient_df_encrypted(username: str) -> pd.DataFrame:
    path = ensure_patient_file(username)
    try:
        with open(path, "rb") as f:
            enc = f.read()
        csvb = decrypt_bytes(enc)
        df = pd.read_csv(BytesIO(csvb))
        return df
    except Exception as e:
        logger.warning(f"load_patient_df_encrypted failed for {username}: {e}")
        # return empty frame with expected columns
        return pd.DataFrame(columns=["timestamp","heart_rate","bp_sys","bp_dia","spo2","risk","age","sex","cholesterol"])

# ---------------- Electromechanical simulation ----------------
def step_simulation(length=256, hr=75, mean_sys=120, mean_dia=80, blockage_level=0.0):
    """
    Simple synthetic ECG + estimated BP generation.
    Returns dict with 'ecg' list, 'estimated_sys', 'estimated_dia'.
    """
    t = np.linspace(0, 1, length)
    ecg = np.zeros(length)
    beats = max(1, int(hr / 60.0))
    beat_positions = np.linspace(0, length-1, beats, dtype=int)
    for bp in beat_positions:
        width = max(1, int(length * 0.005))
        g = np.exp(-0.5 * ((np.arange(length) - bp) / width) ** 2)
        ecg += g * (1 + 0.15 * np.random.randn())
    ecg += 0.05 * np.sin(2 * np.pi * 1 * t) + 0.02 * np.random.randn(length)
    # normalize to 0..1
    ecg = (ecg - np.min(ecg)) / (np.ptp(ecg) + 1e-9)
    # BP estimate small noise + blockage reduce systolic
    sys_noise = np.random.normal(0, 3)
    dia_noise = np.random.normal(0, 2)
    estimated_sys = max(80, mean_sys + (hr - 70) * 0.5 + sys_noise - blockage_level * 20)
    estimated_dia = max(50, mean_dia + (hr - 70) * 0.2 + dia_noise - blockage_level * 10)
    # return
    return {
        "ecg": ecg.tolist(),
        "estimated_sys": float(round(estimated_sys, 1)),
        "estimated_dia": float(round(estimated_dia, 1))
    }

# ---------------- Model init/load ----------------
def init_or_load_model():
    """
    Load a pre-trained RandomForest model if available, otherwise create a synthetic one,
    fit it, and persist it to MODEL_PATH.
    """
    try:
        if MODEL_PATH.exists():
            clf = joblib.load(MODEL_PATH)
            logger.info("Loaded model from disk.")
            return clf
    except Exception as e:
        logger.warning(f"Could not load model: {e}")

    # Synthetic training dataset
    X = []
    y = []
    rng = np.random.RandomState(42)
    for _ in range(2000):
        age = int(rng.randint(20, 80))
        sex = int(rng.rand() < 0.5)  # 0 or 1
        hr = int(rng.randint(50, 120))
        bp_sys = int(rng.randint(100, 160))
        bp_dia = int(rng.randint(60, 100))
        spo2 = int(rng.randint(88, 100))
        chol = int(rng.randint(150, 280))
        risk = 1 if (hr > 110 or bp_sys > 140 or spo2 < 92 or chol > 240 or age > 65) else 0
        X.append([age, sex, hr, bp_sys, bp_dia, spo2, chol])
        y.append(risk)
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(np.array(X), np.array(y))
    try:
        joblib.dump(clf, MODEL_PATH)
    except Exception as e:
        logger.warning(f"Could not save model to {MODEL_PATH}: {e}")
    logger.info("Initialized synthetic model.")
    return clf

model = init_or_load_model()
FEATURES = ["age", "sex", "heart_rate", "bp_sys", "bp_dia", "spo2", "cholesterol"]

# ---------------- Recommender ----------------
def recommend(payload: dict, final_risk: int = 0, blockage_info: dict = None):
    """
    Simple rule-based recommendation list based on payload and risk flags.
    """
    recs = []
    hr = int(payload.get("heart_rate", 0))
    bp_sys = int(payload.get("bp_sys", 0))
    spo2 = int(payload.get("spo2", 0))
    chol = int(payload.get("cholesterol", 0))
    age = int(payload.get("age", 0))

    if final_risk >= 1:
        recs.append("High risk detected — consult a cardiologist.")
    if hr > 100:
        recs.append("Elevated heart rate — rest and monitor; seek care if symptomatic.")
    if bp_sys > 140:
        recs.append("High systolic blood pressure — review medications / seek clinician advice.")
    if spo2 and spo2 < 94:
        recs.append("Low SpO₂ — consider oxygen assessment and consult physician.")
    if chol and chol > 240:
        recs.append("High cholesterol — lipid profile and dietary changes recommended.")
    if age and age > 60:
        recs.append("Older age — regular follow-up recommended.")
    if blockage_info and blockage_info.get("description"):
        recs.append("Blockage info: " + blockage_info.get("description"))
    if not recs:
        recs.append("Stable — continue regular monitoring and healthy lifestyle.")
    return recs

# ---------------- Part 2/4 ----------------
# Streamlit config
st.set_page_config(page_title="Adaptive Cardiology Care", layout="wide", initial_sidebar_state="expanded")

# Compatibility alias for older streamlit versions
if not hasattr(st, "experimental_rerun"):
    try:
        st.experimental_rerun = st.rerun
    except Exception:
        pass

# ---------------- Authentication ----------------
if "auth" not in st.session_state:
    st.session_state.auth = {"logged_in": False, "username": None, "role": None}

# Show login/signup if not logged in
if not st.session_state.auth["logged_in"]:
    st.title("🔐 Adaptive Personalized Cardiology Care — Login / Sign up")
    auth_col1, auth_col2 = st.columns(2)

    with auth_col1:
        st.subheader("Login")
        login_username = st.text_input("Username", key="login_user")
        login_password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login"):
            if not login_username or not login_password:
                st.warning("Enter username and password.")
            else:
                db = load_user_db()
                if login_username in db:
                    entry = db.get(login_username, {})
                    hashed = entry.get("password_hashed")
                    if hashed and check_password(login_password, hashed):
                        st.session_state.auth = {"logged_in": True, "username": login_username, "role": entry.get("role", "patient")}
                        st.success(f"Logged in as {login_username} ({st.session_state.auth['role']})")
                        # ensure patient file if patient
                        if st.session_state.auth["role"] == "patient":
                            ensure_patient_file(login_username)
                        try:
                            st.experimental_rerun()
                        except Exception:
                            st.rerun()
                    else:
                        st.error("Invalid credentials.")
                else:
                    st.error("User not found.")

    with auth_col2:
        st.subheader("Sign Up")
        signup_username = st.text_input("Choose username", key="signup_user")
        signup_password = st.text_input("Choose password", type="password", key="signup_pass")
        signup_role = st.selectbox("Role", ["patient", "clinician"], key="signup_role")
        signup_age = None; signup_sex = None
        if signup_role == "patient":
            signup_age = st.number_input("Age", min_value=10, max_value=120, value=25, key="signup_age")
            signup_sex = st.selectbox("Sex", ["Male", "Female"], key="signup_sex")
        if st.button("Create Account"):
            if not signup_username or not signup_password:
                st.warning("Choose a username and password.")
            else:
                db = load_user_db()
                if signup_username in db:
                    st.warning("Username already exists.")
                else:
                    try:
                        hashed = hash_password(signup_password)
                        db[signup_username] = {"password_hashed": hashed, "role": signup_role, "age": signup_age, "sex": signup_sex}
                        save_user_db(db)
                        if signup_role == "patient":
                            ensure_patient_file(signup_username)
                        st.success(f"Account created for {signup_username}. Please login.")
                    except Exception as e:
                        st.error(f"Could not create account: {e}")
    st.stop()

# ---------------- Logged-in UI header ----------------
logged_in_user = st.session_state.auth["username"]
logged_in_role = st.session_state.auth["role"]

st.sidebar.markdown(f"### 👤 {logged_in_user} ({logged_in_role})")
if st.sidebar.button("Logout"):
    st.session_state.auth = {"logged_in": False, "username": None, "role": None}
    try:
        st.experimental_rerun()
    except Exception:
        st.rerun()

st.title("🩺 Adaptive Personalized Cardiology Care — Live Monitoring Dashboard")

# ---------------- Session defaults ----------------
if "ble_client" not in st.session_state: st.session_state.ble_client = None
if "ble_connected" not in st.session_state: st.session_state.ble_connected = False
if "ble_devices" not in st.session_state: st.session_state.ble_devices = []
if "ble_logs" not in st.session_state: st.session_state.ble_logs = []
if "latest_hr" not in st.session_state: st.session_state.latest_hr = None
if "monitoring" not in st.session_state: st.session_state.monitoring = False
if "last_update" not in st.session_state: st.session_state.last_update = 0
if "ble_sim_running" not in st.session_state: st.session_state.ble_sim_running = False
if "pdf_ready" not in st.session_state: st.session_state.pdf_ready = None
if "result" not in st.session_state:
    st.session_state.result = {"final_risk_label": 0, "alerts": [], "blockage_info": {"description": "No data yet"}}
if "payload" not in st.session_state:
    st.session_state.payload = {"age": 0, "heart_rate": 0, "bp_sys": 0, "bp_dia": 0, "spo2": 0, "cholesterol": 0}
if "data" not in st.session_state:
    # load patient data (for patient users default to their own)
    patient_default = logged_in_user if logged_in_role == "patient" else None
    if patient_default:
        st.session_state.data = load_patient_df_encrypted(patient_default)
    else:
        st.session_state.data = pd.DataFrame(columns=["timestamp","heart_rate","bp_sys","bp_dia","spo2","risk","age","sex","cholesterol"])

# ---------------- BLE helpers ----------------
async def scan_ble_devices_async(timeout=5.0):
    devices = []
    if BLE_AVAILABLE:
        try:
            try:
                discovered = await BleakScanner.discover(timeout=timeout, adapter="auto")
            except TypeError:
                discovered = await BleakScanner.discover(timeout=timeout)
        except Exception as e:
            logger.warning(f"Bleak discovery failed: {e}")
            discovered = []
        for d in discovered:
            devices.append((d.name or "Unknown", d.address))
    # always include simulated device
    devices.append(("SIM_HR_PULSE", "SIM-0001"))
    return devices

def start_simulated_ble_stream(callback, interval=1.0):
    """
    Start a background simulated BLE stream that calls callback(sender, data)
    where data is bytes([0x00, hr])
    """
    async def sim_loop():
        while st.session_state.get("ble_sim_running", False):
            hr = int(np.random.randint(60, 110))
            data = bytes([0x00, hr])
            try:
                callback(None, data)
            except Exception:
                pass
            await asyncio.sleep(interval)

    st.session_state.ble_sim_running = True
    try:
        loop = asyncio.get_running_loop()
        st.session_state.ble_sim_task = loop.create_task(sim_loop())
    except RuntimeError:
        # not running in an asyncio loop; spawn in a thread
        def runner():
            asyncio.run(sim_loop())
        import threading
        t = threading.Thread(target=runner, daemon=True)
        t.start()
        st.session_state.ble_sim_task = t

def stop_simulated_ble_stream():
    st.session_state.ble_sim_running = False
    # background task will exit naturally

# ---------------- BLE Sidebar Controls and Uploaders ----------------
st.sidebar.markdown("### 📡 BLE & Inputs")
if logged_in_role in ["admin", "clinician", "patient"]:
    if st.sidebar.button("🔍 Scan for Nearby Devices", key="scan"):
        try:
            devices = asyncio.run(scan_ble_devices_async(timeout=4.0))
            st.session_state.ble_devices = devices
            st.sidebar.success(f"Found {len(devices)} device(s).")
            try:
                st.experimental_rerun()
            except Exception:
                st.rerun()
        except Exception as e:
            st.sidebar.error(f"Scan failed: {e}")

    if st.session_state.ble_devices:
        labels = [f"{n} ({a})" for n, a in st.session_state.ble_devices]
        sel = st.sidebar.selectbox("Select a Device", labels, key="dev_choice")
        selected_address = sel.split("(")[-1].strip(")")
    else:
        selected_address = st.sidebar.text_input("Manual MAC Address", "", key="mac")

    if st.sidebar.button("🔗 Connect", key="connect"):
        if selected_address.startswith("SIM"):
            def cb(sender, data):
                try:
                    hr_val = int(data[1])
                except Exception:
                    hr_val = None
                if hr_val is not None:
                    st.session_state.latest_hr = hr_val
                    st.session_state.ble_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] SIM HR: {hr_val}")
            try:
                start_simulated_ble_stream(cb, interval=1.0)
                st.session_state.ble_connected = True
                st.sidebar.success("Connected to SIM device.")
            except Exception as e:
                st.sidebar.error(f"Could not start SIM device: {e}")
        else:
            if not BLE_AVAILABLE:
                st.sidebar.error("Bleak is not available. Install bleak to connect to BLE devices.")
            else:
                try:
                    async def connect_test(addr):
                        client = BleakClient(addr)
                        await client.connect(timeout=6.0)
                        def hr_cb(sender, data):
                            try:
                                hr_val = int(data[1])
                                st.session_state.latest_hr = hr_val
                                st.session_state.ble_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] HR: {hr_val}")
                            except Exception:
                                pass
                        try:
                            await client.start_notify(HR_CHAR_UUID, hr_cb)
                        except Exception:
                            pass
                        st.session_state.ble_client = client
                        st.session_state.ble_connected = True
                    asyncio.run(connect_test(selected_address))
                    st.sidebar.success("Connected (BLE).")
                except Exception as e:
                    st.sidebar.error(f"Connect failed: {e}")

    if st.sidebar.button("🔴 Disconnect", key="disconnect"):
        if st.session_state.ble_connected:
            if st.session_state.ble_sim_running:
                stop_simulated_ble_stream()
                st.session_state.ble_connected = False
                st.sidebar.info("Simulated device stopped.")
            else:
                try:
                    if st.session_state.ble_client:
                        async def disconnect_c():
                            try:
                                await st.session_state.ble_client.disconnect()
                            except Exception:
                                pass
                        asyncio.run(disconnect_c())
                    st.session_state.ble_client = None
                    st.session_state.ble_connected = False
                    st.sidebar.info("BLE disconnected.")
                except Exception as e:
                    st.sidebar.error(f"Disconnect error: {e}")
        else:
            st.sidebar.info("No device connected.")
else:
    st.sidebar.info("BLE disabled for guest users.")

st.sidebar.markdown("---")
mri_file = st.sidebar.file_uploader("Upload MRI/CT Image", type=["png","jpg","jpeg"], key="mri")
ehr_file = st.sidebar.file_uploader("Upload EHR JSON", type=["json"], key="ehr")

# ---------------- Live logs expander ----------------
with st.expander("📜 Live BLE & System Logs", expanded=False):
    logs = st.session_state.ble_logs[-40:]
    if logs:
        for l in reversed(logs):
            st.text(l)
    else:
        st.text("No logs yet.")

# ---------------- Monitoring controls ----------------
col1, col2 = st.columns(2)
if col1.button("▶ Start Live Monitoring"):
    if logged_in_role == "guest":
        st.warning("Guest users cannot start monitoring.")
    else:
        st.session_state.monitoring = True
if col2.button("⏹ Stop Monitoring"):
    st.session_state.monitoring = False

# ---------------- Basic Chatbot placeholder (will be replaced/enhanced in later part) ----------------
st.sidebar.markdown("### 🤖 Health Chatbot")
chat_query = st.sidebar.text_input("Ask the assistant (condition, advice, data queries)", key="chat_query")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if chat_query:
    # placeholder response until Gemini integration/advanced logic added in Part 3/4
    st.session_state.chat_history.append({"q": chat_query, "a": "Processing...", "ts": datetime.utcnow().isoformat()})
if st.session_state.chat_history:
    with st.sidebar.expander("Chat history", expanded=False):
        for item in reversed(st.session_state.chat_history[-12:]):
            st.markdown(f"**Q:** {item['q']}  \n**A:** {item['a']}  \n*{item['ts']}*")

# ---------------- Part 3/4 ----------------
# Contains: monitoring loop, inference, visualization, explainability, PDF report generation

# ---------------- Local Inference ----------------
def local_infer(payload):
    """
    Perform local inference using RandomForest model.
    Returns dict with 'final_risk_label', 'alerts', 'blockage_info'.
    """
    if model is None:
        return {"final_risk_label":0,"alerts":[],"blockage_info":{"description":"Model not loaded"}}
    feats = [payload.get(k,0) for k in FEATURES]
    try:
        pred = int(model.predict([feats])[0])
    except Exception:
        pred = 0
    alerts = []
    if payload.get("heart_rate",0) > 110: alerts.append("Tachycardia")
    if payload.get("bp_sys",0) > 140: alerts.append("High BP")
    if payload.get("spo2",100) < 92: alerts.append("Low SpO₂")
    return {"final_risk_label": pred, "alerts": alerts, "blockage_info": {"description": "Stable cardiac function"}}

# ---------------- Monitoring loop ----------------
refresh_rate = st.sidebar.slider("Refresh Interval (seconds)", 1, 10, 2, key="refresh_rate")

if st.session_state.monitoring:
    st_autorefresh(interval=refresh_rate * 1000, key="auto_refresh_ping")
    now = time.time()
    if now - st.session_state.last_update >= refresh_rate:
        st.session_state.last_update = now

        ehr_data = {}
        if ehr_file:
            try:
                ehr_file.seek(0)
                ehr_data = json.load(ehr_file)
            except Exception:
                ehr_data = {}

        blockage_level = 0.4 if ehr_data.get("known_blockage", False) else 0.0
        if st.session_state.ble_connected and st.session_state.latest_hr:
            hr = int(st.session_state.latest_hr)
        else:
            hr = int(np.random.randint(60,110))

        sim = step_simulation(length=256, hr=hr, mean_sys=130, mean_dia=85, blockage_level=blockage_level)
        ecg_signal = sim.get("ecg", [])

        payload_local = {
            "patient_id": logged_in_user,
            "timestamp": datetime.utcnow().isoformat(),
            "heart_rate": hr,
            "bp_sys": sim.get("estimated_sys", 130),
            "bp_dia": sim.get("estimated_dia", 85),
            "spo2": int(np.random.randint(90,99)),
            "age": int(user_db.get(logged_in_user, {}).get("age", np.random.randint(25,70))),
            "sex": 0 if str(user_db.get(logged_in_user, {}).get("sex","M")).lower().startswith("m") else 1,
            "cholesterol": int(np.random.randint(160,260)),
        }

        # Inference
        res = local_infer(payload_local)
        st.session_state.payload = payload_local
        st.session_state.result = res

        # Append record
        row = {
            "timestamp": payload_local["timestamp"],
            "heart_rate": payload_local["heart_rate"],
            "bp_sys": payload_local["bp_sys"],
            "bp_dia": payload_local["bp_dia"],
            "spo2": payload_local["spo2"],
            "risk": res.get("final_risk_label", 0),
            "age": payload_local["age"],
            "sex": payload_local["sex"],
            "cholesterol": payload_local["cholesterol"]
        }
        st.session_state.data = pd.concat([st.session_state.data, pd.DataFrame([row])], ignore_index=True)
        if logged_in_role == "patient" and logged_in_user:
            save_patient_df_encrypted(logged_in_user, st.session_state.data)

    # ---------------- Display metrics ----------------
    last_row = st.session_state.data.iloc[-1] if len(st.session_state.data) > 0 else None
    st.subheader(f"👤 Patient: {logged_in_user} — Role: {logged_in_role}")
    c1, c2, c3 = st.columns(3)
    if last_row is not None:
        c1.metric("Heart Rate (bpm)", int(last_row["heart_rate"]))
        c2.metric("Blood Pressure", f"{int(last_row['bp_sys'])}/{int(last_row['bp_dia'])}")
        c3.metric("SpO₂ (%)", int(last_row["spo2"]))
    else:
        c1.metric("Heart Rate (bpm)", "N/A")
        c2.metric("Blood Pressure", "N/A")
        c3.metric("SpO₂ (%)", "N/A")

    # Alerts
    if st.session_state.result.get("alerts"):
        st.warning(", ".join(st.session_state.result.get("alerts")))
    else:
        st.success("✅ No active alerts")

    # ---------------- Vital trends plot ----------------
    st.markdown("### 📈 Vital Trends")
    if len(st.session_state.data) > 1:
        fig_v = go.Figure()
        fig_v.add_trace(go.Scatter(y=st.session_state.data["heart_rate"], mode="lines+markers", name="HR"))
        fig_v.add_trace(go.Scatter(y=st.session_state.data["bp_sys"], mode="lines+markers", name="Systolic BP"))
        fig_v.add_trace(go.Scatter(y=st.session_state.data["spo2"], mode="lines+markers", name="SpO₂"))
        fig_v.update_layout(template="plotly_dark", height=320, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_v, use_container_width=True)
        # ---------------- Data Export Section (Patient + Admin) ----------------
st.markdown("### 💾 Export Patient Data")

def get_patient_df(username):
    """Helper: load and decrypt a patient's CSV data"""
    try:
        return load_patient_df_encrypted(username)
    except Exception as e:
        st.warning(f"Could not load data for {username}: {e}")
        return pd.DataFrame()

# --- PATIENT / CLINICIAN VIEW ---
if logged_in_role in ["patient", "clinician"]:
    if not st.session_state.data.empty:
        csv_buffer = st.session_state.data.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"📥 Download {patient}'s Data (CSV)",
            data=csv_buffer,
            file_name=f"{patient}_records_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.caption("Includes all vital readings (heart rate, BP, SpO₂, cholesterol, risk, etc.)")
    else:
        st.warning("No data available yet for this patient.")

# --- ADMIN VIEW: COMBINED DATA EXPORT ---
elif logged_in_role == "admin":
    st.info("Administrator mode: Export data for all patients.")
    db = load_user_db()
    all_patients = [u for u, v in db.items() if v.get("role") == "patient"]

    if st.button("📊 Load All Patient Data"):
        all_dfs = []
        for p in all_patients:
            df_p = get_patient_df(p)
            if not df_p.empty:
                df_p["patient_id"] = p
                all_dfs.append(df_p)

        if all_dfs:
            combined_df = pd.concat(all_dfs, ignore_index=True)
            csv_data = combined_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Combined Patient Records (CSV)",
                data=csv_data,
                file_name=f"all_patients_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.success(f"Loaded and merged {len(all_dfs)} patient datasets successfully.")
            with st.expander("Preview Combined Data", expanded=False):
                st.dataframe(combined_df.head(20))
        else:
            st.warning("No patient records found.")
    else:
        st.caption("Click above to fetch and combine all encrypted patient datasets.")


    # ---------------- ECG waveform plot ----------------
    st.markdown("### 🫀 ECG Waveform")
    if "ecg_signal" in locals() and ecg_signal:
        fig_ecg = go.Figure()
        fig_ecg.add_trace(go.Scatter(y=ecg_signal, mode="lines", name="ECG"))
        fig_ecg.update_layout(template="plotly_dark", height=240)
        st.plotly_chart(fig_ecg, use_container_width=True)
    else:
        st.info("ECG signal unavailable.")

    # ---------------- Explainability ----------------
    st.markdown("### 🧩 Explainability & Insights")
    try:
        fi = model.feature_importances_ if model is not None else np.zeros(len(FEATURES))
        df_imp = pd.DataFrame({"Feature": FEATURES, "Importance": fi}).sort_values("Importance", ascending=False)
        fig_imp = px.bar(df_imp, x="Importance", y="Feature", orientation="h", title="Feature Importance")
        st.plotly_chart(fig_imp, use_container_width=True)
    except Exception:
        st.info("Model explainability unavailable.")

    # ---------------- Recommendations ----------------
    st.markdown("### ✅ Personalized Recommendations")
    recs = recommend(st.session_state.payload, final_risk=st.session_state.result.get("final_risk_label",0))
    for r in recs:
        st.write("- " + r)

    # ---------------- Admin PDF Report ----------------
    if logged_in_role == "admin":
        st.markdown("### 🧾 Generate & Download Report (Admin)")
        if st.button("📄 Generate Full Patient Report"):
            temp_dir = tempfile.mkdtemp()
            vitals_path = os.path.join(temp_dir, "vitals.png")
            ecg_path = os.path.join(temp_dir, "ecg.png")
            imp_path = os.path.join(temp_dir, "importance.png")

            try:
                fig_v.write_image(vitals_path)
                fig_ecg.write_image(ecg_path)
                fig_imp.write_image(imp_path)
            except Exception as e:
                logger.warning(f"Could not export images for PDF: {e}")

            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", "B", 16)
            pdf.cell(0, 10, "Adaptive Cardiology Care — Patient Report", ln=True, align="C")
            pdf.set_font("Arial", size=12)
            pdf.cell(0, 8, f"Patient ID: {logged_in_user}", ln=True)
            pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
            pdf.ln(5)
            if last_row is not None:
                pdf.cell(0, 8, f"Heart Rate: {int(last_row['heart_rate'])} bpm", ln=True)
                pdf.cell(0, 8, f"Blood Pressure: {int(last_row['bp_sys'])}/{int(last_row['bp_dia'])} mmHg", ln=True)
                pdf.cell(0, 8, f"SpO₂: {int(last_row['spo2'])} %", ln=True)
                pdf.ln(4)
            pdf.multi_cell(0, 8, f"Blockage Info: {st.session_state.result.get('blockage_info',{}).get('description','N/A')}")
            pdf.ln(4)
            for title, pth in [("Vital Trends", vitals_path), ("ECG Waveform", ecg_path), ("Feature Importance", imp_path)]:
                if os.path.exists(pth):
                    pdf.set_font("Arial", "B", 12)
                    pdf.cell(0, 8, title, ln=True)
                    try:
                        pdf.image(pth, w=170)
                    except Exception:
                        pass
                    pdf.ln(6)
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 8, "Recommendations:", ln=True)
            pdf.set_font("Arial", size=11)
            for rec in recs:
                pdf.multi_cell(0,7, "- " + rec)
            pdf.ln(6)
            pdf.set_font("Arial", "I", 9)
            pdf.cell(0, 8, "Generated by Adaptive Cardiology Care — © 2025", align="C")
            try:
                out_s = pdf.output(dest='S').encode('latin-1')
                buf = BytesIO(out_s)
                buf.seek(0)
                st.session_state.pdf_ready = buf
                st.success("PDF generated and ready to download.")
            except Exception as e:
                st.error(f"Failed to generate PDF: {e}")

        if st.session_state.pdf_ready:
            st.download_button("📥 Download PDF Report", data=st.session_state.pdf_ready,
                               file_name=f"{logged_in_user}_report_{int(time.time())}.pdf", mime="application/pdf")

else:
    st.info("⏸ Monitoring stopped. Click Start to begin monitoring.")
# ---------------- Part 4/4 ----------------
# Gemini integration (Google Generative AI)
try:
    import google.generativeai as genai
except Exception:
    # best-effort install if missing (only do this in dev; in production install via requirements.txt)
    try:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "google-generativeai"], check=True)
        import google.generativeai as genai
    except Exception as e:
        logger.warning(f"Could not import/install google-generativeai: {e}")
        genai = None

# Configure Gemini API key
# NOTE: For security, it's recommended to set GEMINI_API_KEY as an environment variable.
# Replace "<PASTE_YOUR_KEY_HERE>" with your key if you prefer hardcoding for local testing only.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "<PASTE_YOUR_KEY_HERE>")
if genai is not None and GEMINI_API_KEY and GEMINI_API_KEY != "<PASTE_YOUR_KEY_HERE>":
    try:
        genai.configure(api_key=GEMINI_API_KEY)
    except Exception as e:
        logger.warning(f"Failed to configure Gemini API key: {e}")

def gemini_chat_response(prompt_text: str, context_data: dict = None, max_output_tokens: int = 512):
    """
    Query Gemini (Generative AI). Returns string or None on failure.
    Uses a safe text-only call.
    """
    if genai is None:
        return None
    try:
        # Construct a clear prompt including structured context
        context_snippet = ""
        if context_data:
            # keep it short to avoid hitting token limits
            try:
                ctx = {k: context_data.get(k) for k in ("vitals","result","patient_id")}
                context_snippet = json.dumps(ctx, default=str)
            except Exception:
                context_snippet = str(context_data)[:1024]
        system_prompt = (
            "You are a clinical assistant for a cardiology monitoring dashboard. "
            "Provide concise, non-judgmental, clinically-aware responses. Use the context if provided. "
            "If the question asks for urgent care, explicitly advise seeking emergency services."
        )
        full_prompt = f"{system_prompt}\n\nContext: {context_snippet}\n\nUser: {prompt_text}\n\nAssistant:"
        # Use the simple generate API
        response = genai.generate(
            model="gemini-pro",
            prompt=full_prompt,
            max_output_tokens=max_output_tokens,
        )
        # response may be a dict-like; check attributes
        if response is None:
            return None
        # newer SDK shapes: response.output[0].content[0].text
        text = None
        try:
            if hasattr(response, "text") and response.text:
                text = response.text
        except Exception:
            pass
        if not text:
            # try nested structure
            try:
                out = response.output
                if isinstance(out, (list, tuple)) and len(out) > 0:
                    part = out[0]
                    if isinstance(part, dict):
                        # attempt different keys
                        for k in ("content", "text", "parts"):
                            if k in part:
                                text = str(part[k])
                                break
            except Exception:
                pass
        if not text:
            # as final fallback, attempt str(response)
            text = str(response)
        return text.strip() if text else None
    except Exception as e:
        logger.warning(f"Gemini query failed: {e}")
        return None

# ---------------- Adaptive retrain helper ----------------
def maybe_retrain_model_for_patient(username: str, min_new_samples: int = 50):
    """
    If patient has provided enough new labeled-ish samples, perform a retrain mixing synthetic + patient rows.
    Returns (bool, msg)
    """
    try:
        db = load_user_db()
        marker = db.get(username, {}).get("retrain_marker", 0)
        df = load_patient_df_encrypted(username)
        if df is None or df.empty:
            return False, "no_data"
        n = len(df)
        if n - marker < min_new_samples:
            return False, "not_enough_new"
        rows = []
        labels = []
        for _, r in df.iterrows():
            try:
                age = int(r.get("age", 50))
            except Exception:
                age = 50
            hr = int(r.get("heart_rate", 70))
            bp_sys = int(r.get("bp_sys", 120))
            bp_dia = int(r.get("bp_dia", 80))
            spo2 = int(r.get("spo2", 98))
            chol = int(r.get("cholesterol", 200))
            sex = int(r.get("sex", 0))
            risk = int(r.get("risk", 0)) if "risk" in r and not pd.isna(r.get("risk")) else (1 if (hr>110 or bp_sys>140 or spo2<92 or chol>240 or age>65) else 0)
            rows.append([age, sex, hr, bp_sys, bp_dia, spo2, chol])
            labels.append(risk)
        if len(rows) < 20:
            return False, "too_small"
        rng = np.random.RandomState(0)
        Xs = []
        ys = []
        for _ in range(1000):
            age = rng.randint(20,80)
            hr = rng.randint(50,120)
            bp_sys = rng.randint(100,160)
            bp_dia = rng.randint(60,100)
            spo2 = rng.randint(88,100)
            chol = rng.randint(150,280)
            risk = 1 if (hr>110 or bp_sys>140 or spo2<92 or chol>240 or age>65) else 0
            Xs.append([age, 0, hr, bp_sys, bp_dia, spo2, chol])
            ys.append(risk)
        X_all = np.vstack([Xs, np.array(rows)])
        y_all = np.concatenate([ys, np.array(labels)])
        clf = RandomForestClassifier(n_estimators=100, random_state=1)
        clf.fit(X_all, y_all)
        try:
            joblib.dump(clf, MODEL_PATH)
        except Exception as e:
            logger.warning(f"Could not save retrained model: {e}")
        db = load_user_db()
        if username in db:
            db[username]["retrain_marker"] = n
        else:
            db[username] = {"retrain_marker": n}
        save_user_db(db)
        # update global model
        global model
        model = clf
        return True, "retrained"
    except Exception as e:
        logger.warning(f"maybe_retrain_model_for_patient failed: {e}")
        return False, "error"

# ---------------- Enhanced Chatbot logic ----------------
def chatbot_answer(user_q: str):
    """
    Enhanced chatbot:
    1) Try Gemini for a contextual response
    2) Fallback to built-in rule-based answers
    """
    q = (user_q or "").strip()
    if not q:
        return "Please ask a question about the patient's vitals, risk, or reports."

    # Build context for Gemini (keep small)
    context = {
        "vitals": {
            "payload": st.session_state.get("payload", {}),
            "result": st.session_state.get("result", {})
        },
        "patient_id": st.session_state.get("auth", {}).get("username")
    }
    gem_reply = gemini_chat_response(q, context_data=context)
    if gem_reply:
        return gem_reply

    # Fallback rule-based responses
    ql = q.lower()
    if "risk" in ql or "score" in ql:
        r = st.session_state.result.get("final_risk_label", 0)
        recs = recommend(st.session_state.payload, final_risk=r, blockage_info=st.session_state.result.get("blockage_info", {}))
        return f"Computed risk label: {r}. Recommendations: {'; '.join(recs)}"
    if any(tok in ql for tok in ["heart", "hr", "pulse"]):
        hr = st.session_state.payload.get("heart_rate", None)
        if hr:
            return f"Latest heart rate: {hr} bpm. {'High — seek care' if hr>110 else 'Within expected range.'}"
        return "No heart rate available right now."
    if "bp" in ql or "blood pressure" in ql:
        sys_v = st.session_state.payload.get("bp_sys", None)
        dia_v = st.session_state.payload.get("bp_dia", None)
        if sys_v and dia_v:
            return f"Latest blood pressure: {sys_v}/{dia_v} mmHg."
        return "No blood pressure readings available."
    if "ecg" in ql or "wave" in ql:
        return "ECG waveform is shown on the dashboard. For interpretation, consult a cardiologist."
    if "chol" in ql or "cholesterol" in ql:
        ch = st.session_state.payload.get("cholesterol", None)
        if ch:
            return f"Latest cholesterol: {ch} mg/dL (>240 is high)."
        return "No cholesterol value recorded."
    # Default fallback
    recs = recommend(st.session_state.payload, final_risk=st.session_state.result.get("final_risk_label",0))
    return "I'm not sure — here are some suggestions: " + " | ".join(recs[:4])

# Replace the placeholder chatbot in UI with the enhanced one
# (This will respond to new queries and update chat_history properly.)
if chat_query:
    ans = chatbot_answer(chat_query)
    st.session_state.chat_history.append({"q": chat_query, "a": ans, "ts": datetime.utcnow().isoformat()})

# When rendering history, show the updated answers (Part 2 created the UI)
if st.session_state.chat_history:
    # We rendered it in Part 2's expander; update to show latest answers
    pass  # no-op; expander will reflect the appended history

# ---------------- Final minor stability fixes ----------------

# Ensure write permissions for model & report dirs
try:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
except Exception as e:
    logger.warning(f"Could not ensure directories: {e}")

# If requests module wasn't importable earlier, try lazy import now
if requests is None:
    try:
        import requests as requests_mod
    except Exception:
        requests_mod = None
    requests = requests_mod

# Ensure session data saved on navigation
if logged_in_role == "patient" and logged_in_user:
    try:
        save_patient_df_encrypted(logged_in_user, st.session_state.data)
    except Exception:
        pass

st.markdown("---")
# ---------------- Meaningful Heart Insights Section ----------------
st.markdown("### ❤️ Cardiac Health Insights")
if st.session_state.result.get("final_risk_label", 0) >= 1:
    st.warning("""
    - Elevated cardiac risk detected — immediate cardiology consultation is advised.
    - Review recent blood pressure, SpO₂, and cholesterol levels.
    - Reduce sodium intake and ensure medication compliance.
    - Avoid strenuous activity until evaluated by a professional.
    """)
else:
    st.success("""
    - Cardiac parameters are within a safe range at this time.
    - Continue routine monitoring every 4–6 hours.
    - Maintain hydration, balanced diet, and light physical activity.
    - Schedule an annual ECG and lipid profile checkup.
    """)
st.markdown("---")

# ---------------- Gemini AI Chatbot (Final Functional & Stable Version) ----------------
import hashlib, json
from datetime import datetime

# Ensure Gemini cache exists
if "ai_chat_cache" not in st.session_state:
    st.session_state.ai_chat_cache = {}
if "ai_last_question" not in st.session_state:
    st.session_state.ai_last_question = None
if "ai_last_answer" not in st.session_state:
    st.session_state.ai_last_answer = None

def gemini_ai_answer(user_q: str):
    """
    Stable Gemini AI integration.
    Responds once per question, deterministic, non-refresh sensitive.
    """
    q = (user_q or "").strip()
    if not q:
        return "Please type your question."

    qkey = hashlib.sha256(q.lower().encode()).hexdigest()
    # If we already have an answer, return cached one
    if qkey in st.session_state.ai_chat_cache:
        return st.session_state.ai_chat_cache[qkey]

    # Build health context snapshot
    context = {
        "heart_rate": st.session_state.payload.get("heart_rate"),
        "bp": f"{st.session_state.payload.get('bp_sys')}/{st.session_state.payload.get('bp_dia')}",
        "spo2": st.session_state.payload.get("spo2"),
        "cholesterol": st.session_state.payload.get("cholesterol"),
        "risk": st.session_state.result.get("final_risk_label"),
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    prompt = f"""
You are an intelligent cardiology assistant AI.
Use this patient's vitals to answer precisely and calmly.

Vitals context:
{json.dumps(context, indent=2)}

User asked: "{q}"

Instructions:
- Be medically factual and concise (max 3 sentences).
- If risk = 1, mention calmly that evaluation by a cardiologist is advisable.
- Do not change answers when the app refreshes.
- Deterministic: same question = same wording.
"""

    ai_reply = None
    try:
        if genai and GEMINI_API_KEY and GEMINI_API_KEY != "<PASTE_YOUR_KEY_HERE>":
            model = genai.GenerativeModel("gemini-pro")
            response = model.generate_content(prompt, generation_config={"temperature": 0.0})
            ai_reply = response.text.strip() if hasattr(response, "text") else str(response)
    except Exception as e:
        logger.warning(f"Gemini AI error: {e}")
        ai_reply = None

    # Fallback if Gemini fails
    if not ai_reply:
        ai_reply = "I'm currently unable to reach the AI service. Please continue monitoring your vitals."

    # Cache final answer and return
    st.session_state.ai_chat_cache[qkey] = ai_reply
    return ai_reply


# ---------------- Chatbot UI ----------------
st.sidebar.markdown("### 🤖 Gemini AI Chatbot")
chat_query = st.sidebar.text_input("Ask your question:", key="chat_input_box")

if st.sidebar.button("Get Answer"):
    if chat_query:
        st.session_state.ai_last_question = chat_query
        ans = gemini_ai_answer(chat_query)
        st.session_state.ai_last_answer = ans
        # append to chat history
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        st.session_state.chat_history.append({
            "q": chat_query,
            "a": ans,
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

# Show last response (static — no rerun effect)
if st.session_state.ai_last_answer:
    st.sidebar.markdown(f"**You asked:** {st.session_state.ai_last_question}")
    st.sidebar.info(st.session_state.ai_last_answer)

# History viewer
if "chat_history" in st.session_state and st.session_state.chat_history:
    with st.sidebar.expander("Chat History", expanded=False):
        for item in reversed(st.session_state.chat_history[-10:]):
            st.markdown(f"**Q:** {item['q']}  \n**A:** {item['a']}  \n*{item['ts']}*")

st.markdown("---")
st.caption("🤖 Gemini AI Chatbot — stable and single-response. Won’t re-run or duplicate on refresh.")

# ---------------- Heart Visualization (LAD/RCA/LCX Highlight) ----------------
st.markdown("### 💓 Heart Visualization")
try:
    if os.path.exists(HEART_IMG_PATH):
        img = Image.open(HEART_IMG_PATH).convert("RGBA")
        overlay = Image.new("RGBA", img.size, (255,255,255,0))
        draw = ImageDraw.Draw(overlay)

        # Analyze blockage and risk info
        desc = st.session_state.result.get("blockage_info", {}).get("description", "")
        risk_val = st.session_state.result.get("final_risk_label", 0)

        # Default healthy color
        color = (0,255,0,60)
        label = "Normal cardiac function"

        if risk_val >= 1:
            color, label = (255,0,0,110), "Elevated cardiac risk"
        elif "LAD" in desc.upper():
            color, label = (255,80,80,120), "LAD region involvement"
        elif "RCA" in desc.upper():
            color, label = (255,165,0,120), "RCA region involvement"
        elif "LCX" in desc.upper():
            color, label = (255,255,0,120), "LCX region involvement"

        # Overlay highlight ellipse
        w, h = img.size
        draw.ellipse([(w*0.3,h*0.45),(w*0.7,h*0.85)], fill=color)

        combined = Image.alpha_composite(img, overlay)
        combined = ImageEnhance.Color(combined).enhance(1.1)
        st.image(combined, caption=f"Heart Visualization — {label}", use_container_width=True)
    else:
        st.warning("⚠️ Place a heart image at assets/heart.jpg to enable visualization.")
except Exception as e:
    st.warning(f"Heart visualization error: {e}")



