# src/simulation/generate_ecg_sequences.py
import numpy as np
import os
from scipy import signal
import json
import random

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ecg")
os.makedirs(OUT_DIR, exist_ok=True)

def synthetic_ecg(length=256, hr=70, noise_level=0.01):
    # very simple synthetic ECG-like using sum of sinusoids + spikes
    t = np.linspace(0, 1, length)
    base = 0.2 * np.sin(2 * np.pi * 1 * t)

    # QRS-like spikes depending on HR
    beats = int(hr / 60)
    ecg = base.copy()
    for b in range(beats):
        idx = int((b / beats) * length)
        # Use the correct Gaussian window (moved to signal.windows)
        spike = signal.windows.gaussian(3, std=0.6)
        ecg[idx:idx + 3] += spike * 1.0

    # Add small P and T waves
    ecg += 0.05 * np.sin(2 * np.pi * 5 * t)
    # Add noise
    ecg += noise_level * np.random.randn(length)
    return ecg.astype(np.float32)

def generate_dataset(n_patients=50, seq_per_patient=100, out_dir=OUT_DIR):
    metadata = []
    for p in range(1, n_patients + 1):
        pid = f"P{p:03d}"
        for s in range(seq_per_patient):
            hr = random.randint(55, 115)
            anomalous = random.random() < 0.05  # 5% anomalies
            noise = 0.01 if not anomalous else 0.2
            ecg = synthetic_ecg(length=256, hr=hr, noise_level=noise)
            fname = f"{pid}_seq{s:03d}.npy"
            np.save(os.path.join(out_dir, fname), ecg)
            metadata.append({
                "file": fname,
                "patient": pid,
                "hr": hr,
                "anomaly": int(anomalous)
            })
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"✅ Saved synthetic ECG dataset for {n_patients} patients in {out_dir}")

if __name__ == "__main__":
    generate_dataset(n_patients=30, seq_per_patient=80)
