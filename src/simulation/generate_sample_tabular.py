import csv, random, os
import numpy as np

# Save the CSV inside ../data/
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_tabular.csv")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

def generate_row(pid):
    age = random.randint(20, 85)
    sex = random.choice([0,1])  # 0 = female, 1 = male
    heart_rate = int(np.clip(random.gauss(75, 12), 45, 160))
    bp_sys = int(np.clip(random.gauss(125, 15), 90, 220))
    bp_dia = int(np.clip(random.gauss(80, 10), 50, 120))
    cholesterol = int(np.clip(random.gauss(190, 40), 100, 350))
    spo2 = int(np.clip(random.gauss(97, 2.5), 80, 100))

    # Compute a risk score using simple rules
    score = 0
    if heart_rate > 110: score += 2
    elif heart_rate > 100: score += 1
    if bp_sys > 140: score += 2
    elif bp_sys > 130: score += 1
    if spo2 < 92: score += 2
    if cholesterol > 240: score += 1
    if age > 65: score += 1

    if score >= 4:
        risk = 2  # high
    elif score >= 2:
        risk = 1  # moderate
    else:
        risk = 0  # low

    return {"patient_id": pid, "age": age, "sex": sex, "heart_rate": heart_rate,
            "bp_sys": bp_sys, "bp_dia": bp_dia, "cholesterol": cholesterol,
            "spo2": spo2, "label": risk}

def main(n_patients=50, records_per_patient=60):
    fieldnames = ["patient_id","age","sex","heart_rate","bp_sys","bp_dia","cholesterol","spo2","label"]
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in range(1, n_patients+1):
            pid = f"P{p:03d}"
            for _ in range(records_per_patient):
                writer.writerow(generate_row(pid))
    print("Wrote", OUT)

if __name__ == "__main__":
    main()
