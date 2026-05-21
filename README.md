# MediAI — Universal Disease Detection System

AI-powered disease detection from biosignals — ECG, PPG, voice, and temperature.
No symptom chatbot. Real signal analysis. Real diagnosis.

---

## What It Detects

| Signal | Source | Diseases |
|--------|--------|---------|
| ECG | Wearable / wristband | 23 heart diseases: MI, AFib, heart failure, arrhythmia |
| PPG | Phone camera (finger) | 12 vascular diseases: hypertension, anemia, sleep apnea |
| Voice | Phone microphone | 12 respiratory/neuro diseases: asthma, COPD, Parkinson's |
| Temperature | IR thermometer | 9 conditions: fever, infections, thyroid disorders |

**Total: 56 diseases detectable from body signals alone**

---

## Project Structure

```
mediai/
├── models/
│   ├── neural_networks.py     ← AI model architecture (ECG, PPG, Voice)
│   ├── train.py               ← Training script
│   └── saved/                 ← Trained model weights go here
├── utils/
│   ├── signal_processor.py    ← Cleans raw biosignals
│   └── diseases.py            ← Disease registry (all 56 diseases)
├── api/
│   ├── server.py              ← FastAPI backend
│   └── init.sql               ← Database schema
├── app/
│   └── App.js                 ← React Native mobile app
├── notebooks/
│   └── train_on_colab.ipynb   ← Google Colab training notebook
├── hardware/
│   └── wearable_spec.md       ← $25 DIY ECG wearable
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Step-by-Step Setup

### STEP 1 — Install Python dependencies

```bash
cd mediai
pip install -r requirements.txt
```

### STEP 2 — Train the AI (free on Google Colab)

1. Go to https://colab.research.google.com
2. Upload `notebooks/train_on_colab.ipynb`
3. Runtime → Change runtime type → T4 GPU
4. Run all cells (takes ~20 minutes)
5. Download `ecg_model_best.pt`
6. Put it in `models/saved/`

### STEP 3 — Start the API server

```bash
# Option A: Direct (development)
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

# Option B: Docker (production)
docker-compose up -d

# Check it's running
curl http://localhost:8000/health
```

### STEP 4 — Test the API

```bash
# Test ECG analysis (demo signal)
python tests/test_api.py

# Or use the Swagger UI
open http://localhost:8000/docs
```

### STEP 5 — Set up the mobile app

```bash
# Install Expo (free React Native framework)
npm install -g expo-cli
npx create-expo-app MediAI
cd MediAI

# Replace App.js with app/App.js from this project
cp ../mediai/app/App.js ./App.js

# Change API_BASE in App.js to your server IP:
# const API_BASE = 'http://YOUR_SERVER_IP:8000';

# Run on your phone
npx expo start
# Scan QR code with Expo Go app
```

### STEP 6 — Deploy to production

```bash
# Get a cheap VPS (Hetzner CX22 = $4.50/month, 2CPU, 4GB RAM)
# SSH into your server
ssh root@YOUR_SERVER_IP

# Install Docker
curl -fsSL https://get.docker.com | sh

# Upload your project
scp -r mediai/ root@YOUR_SERVER_IP:/app/mediai

# Start everything
cd /app/mediai
docker-compose up -d

# Get free HTTPS certificate
apt install certbot
certbot certonly --standalone -d your-domain.com
# Copy certs to ./ssl/
```

---

## API Reference

### Check health
```http
GET /health
```
```json
{
  "status": "online",
  "models_loaded": true,
  "detectable_diseases": 47
}
```

### Analyze ECG
```http
POST /analyze/ecg
Content-Type: application/json

{
  "signal": [0.1, 0.2, 1.5, -0.3, ...],  // 5000 values (10s at 500Hz)
  "sampling_rate": 500,
  "patient_age": 35
}
```

### Analyze PPG (phone camera)
```http
POST /analyze/ppg
{
  "signal": [0.5, 0.6, 0.7, ...],  // 1920 values (30s at 64Hz)
  "sampling_rate": 64
}
```

### Analyze Voice
```http
POST /analyze/voice
{
  "audio_data": [0.01, 0.02, ...],  // 5 seconds of audio
  "sampling_rate": 22050
}
```

### Full Body Scan
```http
POST /analyze/full
{
  "ecg_signal": [...],
  "ppg_signal": [...],
  "voice_audio": [...],
  "temperature_celsius": 37.2,
  "patient_age": 30
}
```

---

## Training Data Sources (All Free)

| Dataset | Size | What's in it |
|---------|------|--------------|
| PTB-XL | 21,837 ECGs | 71 disease labels, expert-annotated |
| MIT-BIH | 48 ECGs | Arrhythmia annotations |
| PhysioNet Challenge 2020 | 43,101 ECGs | 27 rhythm labels |
| ICBEB 2018 | 6,877 ECGs | 9 rhythm classes |
| BIDMC PPG | 53 recordings | PPG + respiration |
| COVID-19 Cough | 924 recordings | COVID vs healthy cough |

All available at physionet.org — free academic use.

---

## Cost Breakdown

| Component | Cost |
|-----------|------|
| Training (Google Colab) | FREE |
| Server (Hetzner CX22) | $4.50/month |
| Domain name | $10/year |
| SSL certificate | FREE (Let's Encrypt) |
| DIY wearable hardware | $25 one-time |
| **Total to launch** | **~$5/month** |

---

## Roadmap

- [x] ECG disease detection model
- [x] PPG disease detection model
- [x] Voice/breath analysis model
- [x] FastAPI backend
- [x] React Native app
- [x] Docker deployment
- [x] DIY wearable hardware spec
- [ ] Train on 100k+ real ECGs
- [ ] Add EEG (brain disease) model
- [ ] Add retina scan model (diabetes, glaucoma)
- [ ] Add blood glucose model (non-invasive)
- [ ] OLED display on wearable
- [ ] FDA Class II medical device registration
- [ ] Hospital API integration

---

## Important Notice

MediAI is designed as a **screening tool** — not a replacement for qualified medical professionals.
All findings should be confirmed by a licensed physician before any medical decisions are made.

Built with ❤️ in Nepal 🇳🇵
