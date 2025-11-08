# src/models/train_autoencoder.py
import numpy as np
import os, json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Conv1D, MaxPool1D, UpSampling1D, Flatten, Reshape
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import joblib

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ecg")
META = os.path.join(DATA_DIR, "metadata.json")
MODEL_OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "models", "ecg_autoencoder.h5")

# Load normal sequences (anomaly=0)
with open(META, "r") as f:
    meta = json.load(f)

X = []
labels = []
for m in meta:
    arr = np.load(os.path.join(DATA_DIR, m["file"]))
    X.append(arr)
    labels.append(m["anomaly"])
X = np.array(X)
labels = np.array(labels)

# Use only normal for training autoencoder
X_norm = X[labels == 0]
# reshape for Conv1D: (n, timesteps, 1)
X_norm = X_norm[..., None]

# simple conv autoencoder
timesteps = X_norm.shape[1]
model = Sequential([
    Input(shape=(timesteps,1)),
    Conv1D(16, 5, activation='relu', padding='same'),
    MaxPool1D(2, padding='same'),
    Conv1D(8, 5, activation='relu', padding='same'),
    MaxPool1D(2, padding='same'),
    Conv1D(8, 5, activation='relu', padding='same'),
    UpSampling1D(2),
    Conv1D(16, 5, activation='relu', padding='same'),
    UpSampling1D(2),
    Conv1D(1, 5, activation='linear', padding='same'),
])

model.compile(optimizer='adam', loss='mse')
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

Xtr, Xval = train_test_split(X_norm, test_size=0.2, random_state=42)
model.fit(Xtr, Xtr, validation_data=(Xval, Xval), epochs=50, batch_size=32, callbacks=[es])

# save
model.save(MODEL_OUT)
print("Saved autoencoder to", MODEL_OUT)

# Compute reconstruction error threshold using validation set
recon = model.predict(Xval)
mse = np.mean((recon - Xval)**2, axis=(1,2))
thresh = np.percentile(mse, 98)  # 98th percentile as threshold
import json
joblib.dump({"threshold": float(thresh)}, os.path.join(os.path.dirname(MODEL_OUT), "ecg_threshold.joblib"))
print("Saved threshold:", thresh)
