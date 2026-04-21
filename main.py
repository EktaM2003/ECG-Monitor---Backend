from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
import os

app = FastAPI(title="ECG Arrhythmia API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Use relative paths for local execution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Attempt to load models, with error handling in case they are missing
try:
    rf          = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
    scaler      = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    feat_names  = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
except FileNotFoundError as e:
    print(f"ERROR: Model file not found. Make sure to download the .pkl files to {MODEL_DIR}")
    print(e)
    # Don't crash immediately so we can at least see the health check if needed, 
    # but prediction will fail later.
    rf = None
    scaler = None
    feat_names = None

label_names = ["Normal", "Supraventricular", "Ventricular"]

def extract_features(signal):
    signal = np.array(signal, dtype=float)
    f = []
    f.append(np.mean(signal))
    f.append(np.std(signal))
    f.append(np.var(signal))
    f.append(np.min(signal))
    f.append(np.max(signal))
    f.append(np.max(signal) - np.min(signal))
    f.append(np.median(signal))
    f.append(np.sum(np.abs(signal)))
    f.append(np.sqrt(np.mean(signal**2)))
    f.append(np.percentile(signal, 25))
    f.append(np.percentile(signal, 75))
    f.append(np.percentile(signal, 75) - np.percentile(signal, 25))
    f.append(skew(signal))
    f.append(kurtosis(signal))
    peaks, _ = find_peaks(signal, height=0.1)
    f.append(len(peaks))
    f.append(float(np.max(signal[peaks])) if len(peaks) > 0 else 0.0)
    f.append(float(np.mean(np.diff(peaks))) if len(peaks) > 1 else 0.0)
    f.append(np.sum(signal**2))
    f.append(np.sum(signal**2) / len(signal))
    f.append(float(np.sum(np.diff(np.sign(signal)) != 0)))
    fft_vals = np.abs(np.fft.fft(signal))[:len(signal)//2]
    f.append(np.mean(fft_vals))
    f.append(np.max(fft_vals))
    f.append(np.std(fft_vals))
    f.append(np.sum(fft_vals**2))
    f.append(float(np.argmax(fft_vals)))
    seg = np.array_split(signal, 5)
    for s in seg:
        f.append(np.mean(s))
        f.append(np.std(s))
    f.append(np.polyfit(range(len(signal)), signal, 1)[0])
    f.append(np.corrcoef(signal[:-1], signal[1:])[0, 1])
    hist, _ = np.histogram(signal, bins=10, density=True)
    hist = hist[hist > 0]
    f.append(-np.sum(hist * np.log(hist)))
    return np.array(f)

class ECGInput(BaseModel):
    signal: List[float]
    patient_id: str = "unknown"

@app.get("/")
def home():
    return {"message": "ECG Arrhythmia API is running locally!", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "model": "Random Forest", "accuracy": "98%"}

@app.post("/predict")
def predict(data: ECGInput):
    if rf is None or scaler is None:
        return {"error": "Machine learning models not loaded. Check the 'models' directory."}
        
    if len(data.signal) != 187:
        return {"error": "Signal must be exactly 187 points"}
        
    features = extract_features(data.signal).reshape(1, -1)
    scaled   = scaler.transform(features)
    pred     = int(rf.predict(scaled)[0])
    proba    = rf.predict_proba(scaled)[0]
    conf     = round(float(np.max(proba)) * 100, 2)
    
    if pred == 0:
        alert = "✅ Normal beat - No action required"
    elif pred == 1:
        alert = "⚠️ Supraventricular detected - Please review"
    else:
        alert = "🚨 Ventricular detected - Immediate review required"
        
    return {
        "patient_id":   data.patient_id,
        "prediction":   label_names[pred],
        "confidence":   f"{conf}%",
        "alert":        alert,
        "probabilities": {
            "Normal":           round(float(proba[0]) * 100, 2),
            "Supraventricular": round(float(proba[1]) * 100, 2),
            "Ventricular":      round(float(proba[2]) * 100, 2)
        }
    }
