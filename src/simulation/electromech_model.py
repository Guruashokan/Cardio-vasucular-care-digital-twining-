# src/simulation/electromech_model.py
"""
Simple electromechanical heart simulator (software-only).
Generates:
 - ECG-like waveform (synthetic)
 - Blood pressure waveform (Windkessel-like)
 - A mechanics metric (stroke_volume proxy)
Blockage_level: 0.0 (none) .. 1.0 (severe) modifies amplitude / shape.
"""

import numpy as np

def simulate_ecg(length=256, hr=70, blockage_level=0.0, noise=0.02):
    """
    Return a length-sample ECG-like signal.
    - hr: heart rate (bpm) — controls QRS spacing.
    - blockage_level: increases QRS width / jitter.
    """
    t = np.linspace(0, 1, length)
    # Base sinusoidal rhythm representing atrial/ventricular baseline
    base = 0.12 * np.sin(2 * np.pi * 5 * t)

    # Number of beats across the window approx proportional to hr
    beats = max(1, int(np.round(hr / 60 * 2)))  # ~2s window feel
    qrs_positions = np.linspace(0, length - 1, beats + 1).astype(int)[:-1]

    ecg = base.copy()
    for pos in qrs_positions:
        width = int(2 + blockage_level * 6)  # QRS width expands with blockage
        amp = 1.2 - blockage_level * 0.6     # amplitude reduces with blockage
        start = max(0, pos - width // 2)
        end = min(length, pos + width // 2 + 1)
        spike = amp * np.exp(-((np.arange(start, end) - pos) ** 2) / (2 * (width/2.0)**2))
        ecg[start:end] += spike

    # Add small T-wave
    ecg += 0.06 * np.sin(2 * np.pi * 2 * t + 0.4)

    # Add noise and slight baseline wander
    ecg += np.random.normal(0, noise, length)
    ecg += 0.01 * np.sin(2 * np.pi * 0.5 * t)

    return ecg.tolist()

def simulate_bp(length=256, mean_sys=120, mean_dia=78, pulse_pressure=42, blockage_level=0.0, noise=1.0):
    """
    Generate a simple systolic/diastolic waveform across samples.
    Returns systolic and diastolic arrays (same length).
    blockage_level increases mean_sys and widens pulse pressure variation.
    """
    t = np.linspace(0, 1, length)
    # baseline systolic waveform (pulsatile)
    beats = max(1, int(np.round((mean_sys/60) * 2)))
    bp = np.zeros(length)
    for i in range(beats):
        center = int((i + 0.5) * length / beats)
        width = int(length/(beats*6) + blockage_level * 3)
        systolic_peak = mean_sys + blockage_level * 15
        peak = systolic_peak * np.exp(-((np.arange(length) - center) ** 2) / (2 * width**2))
        bp += peak

    # add diastolic baseline and pulsatile offset
    diastolic = mean_dia + 0.2 * bp / (np.max(bp) + 1e-6)
    bp = diastolic + bp * (pulse_pressure / (np.max(bp) + 1e-6))
    bp += np.random.normal(0, noise, length)
    # Clip sensible values
    bp = np.clip(bp, 40, 260)
    return bp.tolist()

def simulate_mechanics(hr=70, blockage_level=0.0):
    """
    Produce a mechanics proxy (stroke volume and cardiac_output).
    stroke_volume decreases with blockage_level; cardiac output = SV * HR.
    Returns (stroke_volume_ml, cardiac_output_lmin)
    """
    base_sv = 70  # ml
    sv = base_sv * (1.0 - 0.4 * blockage_level)  # up to 40% drop
    co = (sv * hr) / 1000.0 * 60.0  # convert ml*HR to L/min
    return float(round(sv, 1)), float(round(co, 2))

def step_simulation(length=256, hr=70, mean_sys=120, mean_dia=78, blockage_level=0.0):
    """
    One-step simulator returns dict with:
    - ecg: list
    - bp_wave: list
    - stroke_volume, cardiac_output
    - vitals summary: hr, sys (approx), dia (approx)
    """
    ecg = simulate_ecg(length=length, hr=hr, blockage_level=blockage_level)
    bp_wave = simulate_bp(length=length, mean_sys=mean_sys, mean_dia=mean_dia, blockage_level=blockage_level)
    sv, co = simulate_mechanics(hr, blockage_level)

    # approximate current systolic/diastolic as local maxima/minima of bp_wave
    sys_est = float(np.percentile(bp_wave, 95))
    dia_est = float(np.percentile(bp_wave, 10))

    return {
        "ecg": ecg,
        "bp_wave": bp_wave,
        "stroke_volume_ml": sv,
        "cardiac_output_lpm": co,
        "estimated_sys": round(sys_est),
        "estimated_dia": round(dia_est)
    }

# Quick CLI demo
if __name__ == "__main__":
    out = step_simulation(hr=78, blockage_level=0.15)
    print("ECG len:", len(out["ecg"]))
    print("BP sample len:", len(out["bp_wave"]))
    print("SV:", out["stroke_volume_ml"], "CO:", out["cardiac_output_lpm"])
