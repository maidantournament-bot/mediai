"""
MediAI Test Suite
Run this to verify everything is working correctly.
Usage: python tests/test_all.py
"""

import sys
import os
import numpy as np
import time

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

PASS = "✓"
FAIL = "✗"
results = []

def test(name, fn):
    try:
        fn()
        print(f"  {PASS} {name}")
        results.append((name, True))
    except Exception as e:
        print(f"  {FAIL} {name}: {e}")
        results.append((name, False))


print("\nMediAI System Tests")
print("=" * 50)

# ── TEST 1: Signal Processors ──────────────────────────────────
print("\n[1] Signal Processors")

def test_ecg_processor():
    from utils.signal_processor import ECGProcessor
    proc = ECGProcessor(sampling_rate=500)
    raw = np.random.randn(5000).astype(np.float32)
    processed = proc.process(raw)
    assert processed.shape == (5000,), f"Wrong shape: {processed.shape}"
    assert processed.dtype == np.float32
    features = proc.extract_features(processed)
    assert 'heart_rate' in features
    assert 'signal_quality' in features

def test_ppg_processor():
    from utils.signal_processor import PPGProcessor
    proc = PPGProcessor(sampling_rate=64)
    raw = np.sin(np.linspace(0, 30, 1920)) + 0.1 * np.random.randn(1920)
    processed = proc.process(raw.astype(np.float32))
    assert processed.shape == (1920,)
    features = proc.extract_features(processed)
    assert 'pulse_rate' in features

def test_voice_processor():
    from utils.signal_processor import VoiceProcessor
    proc = VoiceProcessor(sampling_rate=22050)
    raw = np.random.randn(22050 * 5).astype(np.float32)
    processed = proc.process(raw)
    assert processed.shape == (22050 * 5,)
    mel = proc.extract_mel_spectrogram(processed)
    assert mel.shape[0] == 128, f"Wrong mel shape: {mel.shape}"

def test_temp_processor():
    from utils.signal_processor import TemperatureProcessor
    proc = TemperatureProcessor()
    features = proc.process(38.5, age=30)
    assert features['is_fever'] == True
    assert features['fever_grade'] == 'moderate'
    features2 = proc.process(36.6, age=25)
    assert features2['is_fever'] == False

test("ECG processor", test_ecg_processor)
test("PPG processor", test_ppg_processor)
test("Voice processor", test_voice_processor)
test("Temperature processor", test_temp_processor)


# ── TEST 2: Disease Registry ───────────────────────────────────
print("\n[2] Disease Registry")

def test_disease_registry():
    from utils.diseases import ECG_DISEASES, PPG_DISEASES, VOICE_DISEASES, TEMP_DISEASES, ALL_DISEASES
    assert len(ECG_DISEASES) == 23, f"Expected 23, got {len(ECG_DISEASES)}"
    assert len(PPG_DISEASES) == 12
    assert len(VOICE_DISEASES) == 12
    assert 'NORMAL' in ECG_DISEASES
    assert 'AFIB' in ECG_DISEASES
    assert 'HYPERTENSION' in PPG_DISEASES
    assert 'ASTHMA' in VOICE_DISEASES

def test_disease_codes_unique():
    from utils.diseases import ECG_DISEASES
    codes = [d['code'] for d in ECG_DISEASES.values()]
    assert len(codes) == len(set(codes)), "Duplicate disease codes!"

test("Disease registry loaded", test_disease_registry)
test("Disease codes unique", test_disease_codes_unique)


# ── TEST 3: Neural Network Models ─────────────────────────────
print("\n[3] Neural Network Models")

def test_ecg_model_forward():
    import torch
    from models.neural_networks import ECGModel
    model = ECGModel(num_classes=23)
    model.eval()
    x = torch.randn(2, 1, 5000)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 23), f"Wrong output shape: {out.shape}"

def test_ppg_model_forward():
    import torch
    from models.neural_networks import PPGModel
    model = PPGModel(num_classes=12)
    model.eval()
    x = torch.randn(2, 1, 1920)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 12)

def test_voice_model_forward():
    import torch
    from models.neural_networks import VoiceModel
    model = VoiceModel(num_classes=12)
    model.eval()
    x = torch.randn(2, 1, 128, 216)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 12)

def test_ecg_predict():
    import torch
    from models.neural_networks import ECGModel
    from utils.signal_processor import ECGProcessor
    model = ECGModel(num_classes=23)
    model.eval()
    proc = ECGProcessor()
    raw = np.random.randn(5000).astype(np.float32)
    processed = proc.process(raw)
    result = model.predict(processed)
    assert 'top_finding' in result
    assert 'detected_diseases' in result
    assert 'probability' in result['top_finding']
    assert 0 <= result['top_finding']['probability'] <= 100

def test_model_sizes():
    import torch
    from models.neural_networks import ECGModel, PPGModel, VoiceModel
    for ModelClass, min_params in [(ECGModel, 500_000), (PPGModel, 100_000), (VoiceModel, 200_000)]:
        model = ModelClass()
        params = sum(p.numel() for p in model.parameters())
        assert params >= min_params, f"{ModelClass.__name__} too small: {params}"

test("ECG model forward pass", test_ecg_model_forward)
test("PPG model forward pass", test_ppg_model_forward)
test("Voice model forward pass", test_voice_model_forward)
test("ECG model prediction", test_ecg_predict)
test("Model parameter counts", test_model_sizes)


# ── TEST 4: Full Pipeline ──────────────────────────────────────
print("\n[4] Full Pipeline (Signal → AI → Result)")

def test_ecg_full_pipeline():
    """Simulate a full ECG scan from raw signal to disease result."""
    from utils.signal_processor import ECGProcessor
    from models.neural_networks import ECGModel

    # Raw signal (simulates what the wearable sends)
    t = np.linspace(0, 10, 5000)
    raw_ecg = (
        np.sin(2 * np.pi * 1.2 * t) +          # Heart beat at 72 BPM
        0.3 * np.sin(2 * np.pi * 2.4 * t) +    # Harmonic
        0.05 * np.random.randn(5000)             # Noise
    ).astype(np.float32)

    # Process
    processor = ECGProcessor(sampling_rate=500)
    processed = processor.process(raw_ecg)
    features = processor.extract_features(processed)

    # Diagnose
    model = ECGModel(num_classes=23)
    model.eval()
    result = model.predict(processed)

    assert result['scan_complete'] if 'scan_complete' in result else True
    assert result['top_finding']['probability'] >= 0
    assert features['signal_quality'] > 0

    print(f"     → Heart rate detected: {features.get('heart_rate', '?')} BPM")
    print(f"     → Signal quality: {features.get('signal_quality', '?')}%")
    print(f"     → Top finding: {result['top_finding']['name']} ({result['top_finding']['probability']}%)")

def test_ppg_full_pipeline():
    from utils.signal_processor import PPGProcessor
    from models.neural_networks import PPGModel

    # Simulate PPG from phone camera (finger on lens)
    t = np.linspace(0, 30, 1920)
    raw_ppg = (
        np.sin(2 * np.pi * 1.1 * t) +
        0.2 * np.sin(4 * np.pi * 1.1 * t) +
        0.03 * np.random.randn(1920)
    ).astype(np.float32)

    processor = PPGProcessor(sampling_rate=64)
    processed = processor.process(raw_ppg)
    features = processor.extract_features(processed)

    model = PPGModel(num_classes=12)
    model.eval()
    result = model.predict(processed)

    print(f"     → Pulse rate: {features.get('pulse_rate', '?')} BPM")
    print(f"     → Top finding: {result['top_finding']['name']} ({result['top_finding']['probability']}%)")

test("ECG full pipeline", test_ecg_full_pipeline)
test("PPG full pipeline", test_ppg_full_pipeline)


# ── TEST 5: API (if running) ───────────────────────────────────
print("\n[5] API Server (skipped if not running)")

def test_api_health():
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:8000/health", timeout=2) as r:
            import json
            data = json.loads(r.read())
            assert data['status'] == 'online'
            print(f"     → API online, models loaded: {data['models_loaded']}")
    except Exception as e:
        raise Exception(f"API not running (start with: uvicorn api.server:app) — {e}")

test("API health check", test_api_health)


# ── SUMMARY ────────────────────────────────────────────────────
print("\n" + "=" * 50)
passed = sum(1 for _, ok in results if ok)
total = len(results)
failed = [(name, ok) for name, ok in results if not ok]

print(f"Results: {passed}/{total} tests passed")

if failed:
    print(f"\nFailed tests:")
    for name, _ in failed:
        print(f"  {FAIL} {name}")
    print("\nRun: pip install -r requirements.txt")
    sys.exit(1)
else:
    print(f"\nAll tests passed! MediAI is ready to run.")
    print("\nNext steps:")
    print("  1. Train the AI: open notebooks/train_on_colab.ipynb in Google Colab")
    print("  2. Start the API: uvicorn api.server:app --port 8000")
    print("  3. Run the app: cd app && npx expo start")
    print("  4. Deploy: docker-compose up -d")
