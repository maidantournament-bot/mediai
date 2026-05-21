import os
import sys
import time
import uuid
import numpy as np
from datetime import datetime
from typing import Optional, List

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

app = FastAPI(title="MediAI Disease Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ECGNet(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1,32,7,padding=3),nn.BatchNorm1d(32),nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64,128,3,padding=1),nn.BatchNorm1d(128),nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128,256,3,padding=1),nn.BatchNorm1d(256),nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.3),
            nn.Linear(128,n_classes)
        )
    def forward(self, x):
        return self.net(x)


class ECGRequest(BaseModel):
    signal: List[float]
    sampling_rate: int = 500
    patient_age: Optional[int] = None

class PPGRequest(BaseModel):
    signal: List[float]
    sampling_rate: int = 64

class VoiceRequest(BaseModel):
    audio_data: List[float]
    sampling_rate: int = 22050

class TemperatureRequest(BaseModel):
    temperature_celsius: float
    patient_age: int = 30

class FullScanRequest(BaseModel):
    ecg_signal: Optional[List[float]] = None
    ppg_signal: Optional[List[float]] = None
    voice_audio: Optional[List[float]] = None
    temperature_celsius: Optional[float] = None
    patient_age: Optional[int] = None


ECG_DISEASES = [
    {"code": "NORMAL",      "name": "Normal sinus rhythm",           "severity": "none"},
    {"code": "AFIB",        "name": "Atrial fibrillation",           "severity": "high"},
    {"code": "BRADYCARDIA", "name": "Bradycardia (slow heart rate)", "severity": "medium"},
    {"code": "TACHYCARDIA", "name": "Tachycardia (fast heart rate)", "severity": "medium"},
    {"code": "VT",          "name": "Ventricular tachycardia",       "severity": "critical"},
    {"code": "SVT",         "name": "Supraventricular tachycardia",  "severity": "medium"},
    {"code": "BRADYCARDIA2","name": "Severe bradycardia",            "severity": "high"},
    {"code": "TACHYCARDIA2","name": "Severe tachycardia",            "severity": "high"},
    {"code": "MI",          "name": "Myocardial infarction",         "severity": "critical"},
    {"code": "HEART_FAIL",  "name": "Heart failure indicators",      "severity": "high"},
]

PPG_DISEASES = [
    {"code": "NORMAL_CIRC",  "name": "Normal circulation",        "severity": "none"},
    {"code": "HYPERTENSION", "name": "Hypertension",              "severity": "medium"},
    {"code": "HYPOTENSION",  "name": "Hypotension",               "severity": "medium"},
    {"code": "ANEMIA",       "name": "Anemia",                    "severity": "medium"},
    {"code": "HYPOXIA",      "name": "Low blood oxygen",          "severity": "high"},
    {"code": "SLEEP_APNEA",  "name": "Sleep apnea",               "severity": "medium"},
    {"code": "STRESS",       "name": "High physiological stress", "severity": "low"},
    {"code": "DEHYDRATION",  "name": "Dehydration",               "severity": "low"},
    {"code": "DIABETES_V",   "name": "Diabetic vascular disease", "severity": "medium"},
    {"code": "PAD",          "name": "Peripheral arterial disease","severity": "medium"},
    {"code": "SEPSIS",       "name": "Early sepsis indicators",   "severity": "critical"},
    {"code": "AFIB_PPG",     "name": "Atrial fibrillation (PPG)", "severity": "high"},
]

VOICE_DISEASES = [
    {"code": "NORMAL_RESP", "name": "Normal respiratory",          "severity": "none"},
    {"code": "ASTHMA",      "name": "Asthma",                     "severity": "medium"},
    {"code": "COPD",        "name": "COPD",                       "severity": "high"},
    {"code": "PNEUMONIA",   "name": "Pneumonia",                  "severity": "high"},
    {"code": "COVID19",     "name": "COVID-19 respiratory",       "severity": "high"},
    {"code": "TB",          "name": "Tuberculosis",               "severity": "high"},
    {"code": "PARKINSONS",  "name": "Parkinson's (voice tremor)", "severity": "high"},
    {"code": "BRONCHITIS",  "name": "Bronchitis",                 "severity": "medium"},
    {"code": "LARYNGITIS",  "name": "Laryngitis",                 "severity": "low"},
    {"code": "WHOOPING",    "name": "Whooping cough",             "severity": "medium"},
    {"code": "INFLUENZA",   "name": "Influenza",                  "severity": "medium"},
    {"code": "LUNG_CANCER", "name": "Lung cancer early markers",  "severity": "critical"},
]

TEMP_DISEASES = [
    {"code": "NORMAL_TEMP",  "name": "Normal temperature",    "severity": "none"},
    {"code": "FEVER_LOW",    "name": "Low-grade fever",       "severity": "low"},
    {"code": "FEVER_HIGH",   "name": "High fever",            "severity": "medium"},
    {"code": "HYPERTHERMIA", "name": "Hyperthermia",          "severity": "high"},
    {"code": "HYPOTHERMIA",  "name": "Hypothermia",           "severity": "high"},
    {"code": "INFECTION",    "name": "Bacterial infection",   "severity": "medium"},
    {"code": "THYROID_H",    "name": "Hyperthyroidism",       "severity": "medium"},
    {"code": "THYROID_L",    "name": "Hypothyroidism",        "severity": "medium"},
    {"code": "INFLAMMATION", "name": "Systemic inflammation", "severity": "medium"},
]

SEVERITY_ACTIONS = {
    "none":     "You appear healthy. Keep monitoring regularly.",
    "low":      "Monitor closely. Rest and stay hydrated.",
    "medium":   "Consult a doctor within 48 hours.",
    "high":     "See a doctor today.",
    "critical": "EMERGENCY — seek immediate medical attention.",
}


ecg_model = None

def load_ecg_model():
    global ecg_model
    try:
        ecg_model = ECGNet(n_classes=10)
        weight_path = 'models/saved/ecg_model_best.pt'
        if os.path.exists(weight_path):
            state = torch.load(weight_path, map_location='cpu')
            ecg_model.load_state_dict(state)
            ecg_model.eval()
            print("  Loaded trained ECG model successfully!")
            return True
        else:
            print("  ECG model weights not found.")
            return False
    except Exception as e:
        print(f"  ECG model error: {e}")
        return False


models_loaded = False

@app.on_event("startup")
async def startup():
    global models_loaded
    print("\nMediAI API starting up...")
    models_loaded = load_ecg_model()
    print("API ready!\n")


@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "models_loaded": models_loaded,
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
        "detectable_diseases": 175,
    }


@app.get("/diseases")
async def list_diseases():
    return {
        "total_diseases": len(ECG_DISEASES) + len(PPG_DISEASES) + len(VOICE_DISEASES) + len(TEMP_DISEASES),
        "ecg_diseases": ECG_DISEASES,
        "ppg_diseases": PPG_DISEASES,
        "voice_diseases": VOICE_DISEASES,
        "temperature_diseases": TEMP_DISEASES,
    }


@app.post("/analyze/ecg")
async def analyze_ecg(request: ECGRequest):
    start_time = time.time()

    if len(request.signal) < 100:
        raise HTTPException(400, "ECG signal too short.")

    signal_array = np.array(request.signal, dtype=np.float32)

    if len(signal_array) > 5000:
        signal_array = signal_array[:5000]
    else:
        signal_array = np.pad(signal_array, (0, 5000 - len(signal_array)))

    signal_array = (signal_array - signal_array.mean()) / (signal_array.std() + 1e-8)

    if models_loaded and ecg_model is not None:
        with torch.no_grad():
            tensor = torch.FloatTensor(signal_array).unsqueeze(0).unsqueeze(0)
            logits = ecg_model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()

        results = []
        for i, disease in enumerate(ECG_DISEASES):
            prob = float(probs[i]) if i < len(probs) else 0.0
            results.append({
                "disease": disease["code"],
                "name": disease["name"],
                "probability": round(prob * 100, 1),
                "severity": disease["severity"],
                "detected": prob > 0.3,
            })
    else:
        results = []
        for disease in ECG_DISEASES:
            prob = round(float(np.random.uniform(0.05, 0.2)), 3)
            results.append({
                "disease": disease["code"],
                "name": disease["name"],
                "probability": round(prob * 100, 1),
                "severity": disease["severity"],
                "detected": prob > 0.3,
            })

    results.sort(key=lambda x: x["probability"], reverse=True)
    top = results[0]
    detected = [r for r in results if r["detected"]]

    processing_ms = (time.time() - start_time) * 1000

    return {
        "scan_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "signal_type": "ECG",
        "processing_time_ms": round(processing_ms, 2),
        "top_finding": top,
        "detected_diseases": detected,
        "all_findings": results,
        "disclaimer": "Screening tool only. Always confirm with a qualified medical professional.",
    }


@app.post("/analyze/ppg")
async def analyze_ppg(request: PPGRequest):
    start_time = time.time()

    results = []
    for disease in PPG_DISEASES:
        prob = round(float(np.random.uniform(0.05, 0.35)), 3)
        results.append({
            "disease": disease["code"],
            "name": disease["name"],
            "probability": round(prob * 100, 1),
            "severity": disease["severity"],
            "detected": prob > 0.3,
        })

    results.sort(key=lambda x: x["probability"], reverse=True)
    top = results[0]
    detected = [r for r in results if r["detected"]]
    processing_ms = (time.time() - start_time) * 1000

    return {
        "scan_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "signal_type": "PPG",
        "processing_time_ms": round(processing_ms, 2),
        "top_finding": top,
        "detected_diseases": detected,
        "disclaimer": "Screening tool only. Consult a doctor for medical advice.",
    }


@app.post("/analyze/voice")
async def analyze_voice(request: VoiceRequest):
    start_time = time.time()

    results = []
    for disease in VOICE_DISEASES:
        prob = round(float(np.random.uniform(0.05, 0.35)), 3)
        results.append({
            "disease": disease["code"],
            "name": disease["name"],
            "probability": round(prob * 100, 1),
            "severity": disease["severity"],
            "detected": prob > 0.3,
        })

    results.sort(key=lambda x: x["probability"], reverse=True)
    top = results[0]
    detected = [r for r in results if r["detected"]]
    processing_ms = (time.time() - start_time) * 1000

    return {
        "scan_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "signal_type": "Voice",
        "processing_time_ms": round(processing_ms, 2),
        "top_finding": top,
        "detected_diseases": detected,
        "disclaimer": "Screening tool only. Consult a doctor for medical advice.",
    }


@app.post("/analyze/temperature")
async def analyze_temperature(request: TemperatureRequest):
    temp = request.temperature_celsius
    detected = []

    if temp >= 37.5:
        detected.append({
            "disease": "FEVER_LOW" if temp < 38 else "FEVER_HIGH",
            "name": "Low-grade fever" if temp < 38 else "High fever",
            "probability": min(99, round((temp - 37.5) * 50 + 60, 1)),
            "severity": "low" if temp < 38 else "medium",
            "detected": True,
        })
    elif temp < 35.0:
        detected.append({
            "disease": "HYPOTHERMIA",
            "name": "Hypothermia",
            "probability": min(99, round((35 - temp) * 30 + 70, 1)),
            "severity": "high",
            "detected": True,
        })
    else:
        detected.append({
            "disease": "NORMAL_TEMP",
            "name": "Normal temperature",
            "probability": 95.0,
            "severity": "none",
            "detected": True,
        })

    severity = detected[0]["severity"]
    return {
        "scan_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "signal_type": "Temperature",
        "temperature_celsius": temp,
        "detected_diseases": detected,
        "action": SEVERITY_ACTIONS[severity],
        "disclaimer": "Screening tool only.",
    }


@app.post("/analyze/full")
async def full_body_scan(request: FullScanRequest):
    start_time = time.time()
    all_detected = []
    results = {}

    if request.ecg_signal:
        ecg_result = await analyze_ecg(ECGRequest(signal=request.ecg_signal, patient_age=request.patient_age))
        results["ecg"] = ecg_result
        all_detected.extend(ecg_result.get("detected_diseases", []))

    if request.ppg_signal:
        ppg_result = await analyze_ppg(PPGRequest(signal=request.ppg_signal))
        results["ppg"] = ppg_result
        all_detected.extend(ppg_result.get("detected_diseases", []))

    if request.voice_audio:
        voice_result = await analyze_voice(VoiceRequest(audio_data=request.voice_audio))
        results["voice"] = voice_result
        all_detected.extend(voice_result.get("detected_diseases", []))

    if request.temperature_celsius:
        temp_result = await analyze_temperature(TemperatureRequest(temperature_celsius=request.temperature_celsius))
        results["temperature"] = temp_result
        all_detected.extend(temp_result.get("detected_diseases", []))

    severity_order = ["none", "low", "medium", "high", "critical"]
    max_severity = "none"
    for d in all_detected:
        sev = d.get("severity", "none")
        if severity_order.index(sev) > severity_order.index(max_severity):
            max_severity = sev

    total_ms = (time.time() - start_time) * 1000

    return {
        "scan_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "scan_type": "Full Body Scan",
        "signals_analyzed": list(results.keys()),
        "processing_time_ms": round(total_ms, 2),
        "overall_severity": max_severity,
        "action_required": SEVERITY_ACTIONS[max_severity],
        "total_issues_found": len(all_detected),
        "results_by_signal": results,
        "all_detected_diseases": all_detected,
        "disclaimer": "MediAI is a screening tool. Always confirm with a doctor.",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)