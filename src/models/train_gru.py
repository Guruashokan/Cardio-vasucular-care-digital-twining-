# src/models/train_gru.py
import numpy as np, os, json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, TimeDistributed
from sklearn.model_selection import train_test_split
import joblib
import pandas as pd

# This script uses the previously created tabular CSV and ECG windows to build sequences
DATA_TAB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_tabular.csv")
ECG_META = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ecg", "metadata.json")

# Load tabular data (simple)
df = pd.read_csv(DATA_TAB)

# For demo: build simple sequences of length T=5 using consecutive rows per patient (synthetic)
T = 5
seqs = []
labels = []
for pid, g in df.groupby("patient_id"):
    arr = g.reset_index(drop=True)
    for i in range(len(arr)-T+1):
        window = arr.loc[i:i+T-1]
        # features per timestep: hr, bp_sys, bp_dia, spo2
        Xw = window[["heart_rate","bp_sys","bp_dia","spo2"]].values
        seqs.append(Xw)
        # label = max label in window (if any high risk)
        labels.append(int(window["label"].max()))
seqs = np.array(seqs)  # shape (n_samples, T, features)
labels = np.array(labels)

# Build GRU
from tensorflow.keras.utils import to_categorical
y = to_categorical(labels, num_classes=3)
Xtr, Xte, ytr, yte = train_test_split(seqs, y, test_size=0.2, random_state=42)

model = Sequential([
    GRU(64, input_shape=(T, seqs.shape[2])),
    Dense(32, activation='relu'),
    Dense(3, activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(Xtr, ytr, validation_data=(Xte,yte), epochs=30, batch_size=32)

OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "models", "gru_risk.h5")
model.save(OUT)
print("Saved GRU model to", OUT)
