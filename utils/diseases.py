"""
MediAI Disease Registry
All diseases the system can detect, organized by signal type.
"""

# ─── ECG DISEASES (from heartbeat signal) ───────────────────────────────────
ECG_DISEASES = {
    # Arrhythmias
    "NORMAL":               {"code": 0,  "severity": "none",     "name": "Normal sinus rhythm"},
    "AFIB":                 {"code": 1,  "severity": "high",     "name": "Atrial fibrillation"},
    "AFL":                  {"code": 2,  "severity": "high",     "name": "Atrial flutter"},
    "SVT":                  {"code": 3,  "severity": "medium",   "name": "Supraventricular tachycardia"},
    "VT":                   {"code": 4,  "severity": "critical", "name": "Ventricular tachycardia"},
    "VFIB":                 {"code": 5,  "severity": "critical", "name": "Ventricular fibrillation"},
    "BRADYCARDIA":          {"code": 6,  "severity": "medium",   "name": "Bradycardia (slow heart rate)"},
    "TACHYCARDIA":          {"code": 7,  "severity": "medium",   "name": "Tachycardia (fast heart rate)"},
    # Heart damage
    "MI_ANTERIOR":          {"code": 8,  "severity": "critical", "name": "Anterior myocardial infarction"},
    "MI_INFERIOR":          {"code": 9,  "severity": "critical", "name": "Inferior myocardial infarction"},
    "MI_LATERAL":           {"code": 10, "severity": "critical", "name": "Lateral myocardial infarction"},
    "LBBB":                 {"code": 11, "severity": "high",     "name": "Left bundle branch block"},
    "RBBB":                 {"code": 12, "severity": "medium",   "name": "Right bundle branch block"},
    "HEART_FAILURE":        {"code": 13, "severity": "high",     "name": "Heart failure"},
    "CARDIOMYOPATHY":       {"code": 14, "severity": "high",     "name": "Cardiomyopathy"},
    "HYPERTROPHY_LEFT":     {"code": 15, "severity": "medium",   "name": "Left ventricular hypertrophy"},
    "HYPERTROPHY_RIGHT":    {"code": 16, "severity": "medium",   "name": "Right ventricular hypertrophy"},
    # Metabolic effects on heart
    "HYPERKALEMIA":         {"code": 17, "severity": "high",     "name": "Hyperkalemia (high potassium)"},
    "HYPOKALEMIA":          {"code": 18, "severity": "medium",   "name": "Hypokalemia (low potassium)"},
    "DIABETES_CARDIAC":     {"code": 19, "severity": "medium",   "name": "Diabetic cardiomyopathy"},
    "LONG_QT":              {"code": 20, "severity": "high",     "name": "Long QT syndrome"},
    "PERICARDITIS":         {"code": 21, "severity": "high",     "name": "Pericarditis"},
    "MYOCARDITIS":          {"code": 22, "severity": "high",     "name": "Myocarditis"},
}

# ─── PPG DISEASES (from blood flow / pulse oximeter) ─────────────────────────
PPG_DISEASES = {
    "NORMAL_CIRCULATION":   {"code": 0,  "severity": "none",     "name": "Normal circulation"},
    "HYPERTENSION":         {"code": 1,  "severity": "medium",   "name": "Hypertension (high blood pressure)"},
    "HYPOTENSION":          {"code": 2,  "severity": "medium",   "name": "Hypotension (low blood pressure)"},
    "ANEMIA":               {"code": 3,  "severity": "medium",   "name": "Anemia"},
    "HYPOXIA":              {"code": 4,  "severity": "high",     "name": "Hypoxia (low blood oxygen)"},
    "PERIPHERAL_ARTERIAL":  {"code": 5,  "severity": "medium",   "name": "Peripheral arterial disease"},
    "DIABETES_VASCULAR":    {"code": 6,  "severity": "medium",   "name": "Diabetic vascular disease"},
    "AFIB_PPG":             {"code": 7,  "severity": "high",     "name": "Atrial fibrillation (PPG)"},
    "STRESS_HIGH":          {"code": 8,  "severity": "low",      "name": "High physiological stress"},
    "SLEEP_APNEA":          {"code": 9,  "severity": "medium",   "name": "Sleep apnea"},
    "RAYNAUD":              {"code": 10, "severity": "low",      "name": "Raynaud's syndrome"},
    "SEPSIS_EARLY":         {"code": 11, "severity": "critical", "name": "Early sepsis indicators"},
}

# ─── VOICE/BREATH DISEASES (from microphone) ─────────────────────────────────
VOICE_DISEASES = {
    "NORMAL_RESPIRATORY":   {"code": 0,  "severity": "none",     "name": "Normal respiratory"},
    "ASTHMA":               {"code": 1,  "severity": "medium",   "name": "Asthma"},
    "COPD":                 {"code": 2,  "severity": "high",     "name": "COPD"},
    "PNEUMONIA":            {"code": 3,  "severity": "high",     "name": "Pneumonia"},
    "COVID19":              {"code": 4,  "severity": "high",     "name": "COVID-19 respiratory"},
    "TUBERCULOSIS":         {"code": 5,  "severity": "high",     "name": "Tuberculosis"},
    "PARKINSONS_VOICE":     {"code": 6,  "severity": "high",     "name": "Parkinson's (voice tremor)"},
    "VOCAL_CORD_DISORDER":  {"code": 7,  "severity": "medium",   "name": "Vocal cord disorder"},
    "BRONCHITIS":           {"code": 8,  "severity": "medium",   "name": "Bronchitis"},
    "PULMONARY_FIBROSIS":   {"code": 9,  "severity": "high",     "name": "Pulmonary fibrosis"},
    "LARYNGITIS":           {"code": 10, "severity": "low",      "name": "Laryngitis"},
    "LUNG_CANCER_EARLY":    {"code": 11, "severity": "critical", "name": "Lung cancer (early markers)"},
}

# ─── TEMPERATURE DISEASES ─────────────────────────────────────────────────────
TEMP_DISEASES = {
    "NORMAL_TEMP":          {"code": 0,  "severity": "none",     "name": "Normal temperature"},
    "FEVER_LOW":            {"code": 1,  "severity": "low",      "name": "Low-grade fever"},
    "FEVER_HIGH":           {"code": 2,  "severity": "medium",   "name": "High fever"},
    "HYPERTHERMIA":         {"code": 3,  "severity": "high",     "name": "Hyperthermia"},
    "HYPOTHERMIA":          {"code": 4,  "severity": "high",     "name": "Hypothermia"},
    "INFECTION_BACTERIAL":  {"code": 5,  "severity": "medium",   "name": "Bacterial infection"},
    "INFLAMMATION":         {"code": 6,  "severity": "medium",   "name": "Systemic inflammation"},
    "THYROID_HYPER":        {"code": 7,  "severity": "medium",   "name": "Hyperthyroidism"},
    "THYROID_HYPO":         {"code": 8,  "severity": "medium",   "name": "Hypothyroidism"},
}

# ─── MASTER DISEASE LIST (all combined) ──────────────────────────────────────
ALL_DISEASES = {}
for d in [ECG_DISEASES, PPG_DISEASES, VOICE_DISEASES, TEMP_DISEASES]:
    ALL_DISEASES.update(d)

SEVERITY_COLORS = {
    "none":     "#1D9E75",
    "low":      "#639922",
    "medium":   "#BA7517",
    "high":     "#D85A30",
    "critical": "#E24B4A",
}

SEVERITY_ACTIONS = {
    "none":     "You are healthy. Keep monitoring.",
    "low":      "Monitor closely. Rest and hydrate.",
    "medium":   "Consult a doctor within 48 hours.",
    "high":     "See a doctor today.",
    "critical": "EMERGENCY — seek immediate medical attention.",
}
