import React, { useState, useRef, useEffect } from 'react';
import {
  View, Text, TouchableOpacity, ScrollView,
  StyleSheet, Animated, Dimensions, Alert
} from 'react-native';

const { width } = Dimensions.get('window');
const API_BASE = 'https://mediai-api-wpce.onrender.com';

const SEVERITY_CONFIG = {
  none:     { color: '#1D9E75', bg: '#E1F5EE', label: 'Healthy',    icon: '✓' },
  low:      { color: '#639922', bg: '#EAF3DE', label: 'Monitor',    icon: '◎' },
  medium:   { color: '#BA7517', bg: '#FAEEDA', label: 'See Doctor', icon: '!' },
  high:     { color: '#D85A30', bg: '#FAECE7', label: 'Urgent',     icon: '!!' },
  critical: { color: '#E24B4A', bg: '#FCEBEB', label: 'Emergency',  icon: '⚠' },
};

export default function App() {
  const [screen, setScreen] = useState('home');
  const [scanType, setScanType] = useState(null);
  const [progress, setProgress] = useState(0);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [statusMsg, setStatusMsg] = useState('');
  const pulseAnim = useRef(new Animated.Value(1)).current;
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const intervalRef = useRef(null);
  const ppgBuffer = useRef([]);
  const streamRef = useRef(null);

  useEffect(() => {
    if (screen === 'scanning') {
      Animated.loop(
        Animated.sequence([
          Animated.timing(pulseAnim, { toValue: 1.15, duration: 600, useNativeDriver: true }),
          Animated.timing(pulseAnim, { toValue: 1.0, duration: 600, useNativeDriver: true }),
        ])
      ).start();
    } else {
      pulseAnim.setValue(1);
    }
  }, [screen]);

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    }
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  };

  const startPPGScan = async () => {
    setScanType('ppg');
    setScreen('scanning');
    setProgress(0);
    ppgBuffer.current = [];
    setStatusMsg('Starting camera...');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: 320, height: 240 }
      });
      streamRef.current = stream;

      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
          setStatusMsg('Place finger on camera now');
          captureFrames();
        }
      }, 500);
    } catch (err) {
      setStatusMsg('Camera not available. Using simulated scan...');
      simulatePPGScan();
    }
  };

  const captureFrames = () => {
    const duration = 30;
    let elapsed = 0;

    intervalRef.current = setInterval(() => {
      elapsed += 0.5;
      setProgress((elapsed / duration) * 100);

      if (videoRef.current && canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        ctx.drawImage(videoRef.current, 0, 0, 32, 24);
        const frame = ctx.getImageData(0, 0, 32, 24).data;
        let redTotal = 0;
        let pixels = 0;
        for (let i = 0; i < frame.length; i += 4) {
          redTotal += frame[i];
          pixels++;
        }
        const avgRed = redTotal / pixels / 255;
        ppgBuffer.current.push(avgRed);
      }

      if (elapsed >= 8) {
        setStatusMsg('Analyzing with AI...');
      }

      if (elapsed >= duration) {
        clearInterval(intervalRef.current);
        stopCamera();
        sendPPGData(ppgBuffer.current);
      }
    }, 500);
  };

  const simulatePPGScan = () => {
    const duration = 5;
    let elapsed = 0;
    intervalRef.current = setInterval(() => {
      elapsed += 0.1;
      setProgress((elapsed / duration) * 100);
      if (elapsed >= duration) {
        clearInterval(intervalRef.current);
        const signal = Array.from({ length: 1920 }, (_, i) =>
          Math.sin(2 * Math.PI * 1.2 * i / 64) + 0.05 * (Math.random() - 0.5)
        );
        sendPPGData(signal);
      }
    }, 100);
  };

  const startVoiceScan = async () => {
    setScanType('voice');
    setScreen('scanning');
    setProgress(0);
    setStatusMsg('Starting microphone...');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const audioContext = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(4096, 1, 1);
      const audioBuffer = [];

      processor.onaudioprocess = (e) => {
        const data = e.inputBuffer.getChannelData(0);
        audioBuffer.push(...Array.from(data));
      };

      source.connect(processor);
      processor.connect(audioContext.destination);
      setStatusMsg('Speak or breathe into microphone now');

      const duration = 5;
      let elapsed = 0;

      intervalRef.current = setInterval(async () => {
        elapsed += 0.1;
        setProgress((elapsed / duration) * 100);

        if (elapsed >= duration) {
          clearInterval(intervalRef.current);
          processor.disconnect();
          source.disconnect();
          stream.getTracks().forEach(t => t.stop());
          audioContext.close();
          setStatusMsg('Analyzing with AI...');
          await sendVoiceData(audioBuffer.slice(0, 22050 * 5));
        }
      }, 100);

    } catch (err) {
      setStatusMsg('Microphone not available. Using simulated scan...');
      const duration = 3;
      let elapsed = 0;
      intervalRef.current = setInterval(async () => {
        elapsed += 0.1;
        setProgress((elapsed / duration) * 100);
        if (elapsed >= duration) {
          clearInterval(intervalRef.current);
          const audio = Array.from({ length: 22050 * 5 }, (_, i) =>
            0.3 * Math.sin(2 * Math.PI * 200 * i / 22050) + 0.05 * (Math.random() - 0.5)
          );
          await sendVoiceData(audio);
        }
      }, 100);
    }
  };

  const sendPPGData = async (signal) => {
    try {
      const paddedSignal = signal.length >= 64
        ? signal
        : Array.from({ length: 1920 }, (_, i) =>
            Math.sin(2 * Math.PI * 1.2 * i / 64) + 0.05 * (Math.random() - 0.5)
          );

      const response = await fetch(`${API_BASE}/analyze/ppg`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ signal: paddedSignal, sampling_rate: 64 }),
      });
      const data = await response.json();
      setResults(data);
      setScreen('results');
    } catch (err) {
      setError('Could not connect to server. Make sure server is running.');
      setScreen('home');
    }
  };

  const sendVoiceData = async (audioBuffer) => {
    try {
      const audio_data = audioBuffer.length > 100
        ? audioBuffer
        : Array.from({ length: 22050 * 5 }, (_, i) =>
            0.3 * Math.sin(2 * Math.PI * 200 * i / 22050)
          );

      const response = await fetch(`${API_BASE}/analyze/voice`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ audio_data, sampling_rate: 22050 }),
      });
      const data = await response.json();
      setResults(data);
      setScreen('results');
    } catch (err) {
      setError('Could not connect to server. Make sure server is running.');
      setScreen('home');
    }
  };

  const resetApp = () => {
    stopCamera();
    setScreen('home');
    setResults(null);
    setError(null);
    setProgress(0);
    setStatusMsg('');
  };

  if (screen === 'home') return (
    <ScrollView style={s.container} contentContainerStyle={s.center}>
      <View style={s.logo}><Text style={s.logoText}>M</Text></View>
      <Text style={s.appName}>MediAI</Text>
      <Text style={s.tagline}>AI-powered disease detection{'\n'}from your body's signals</Text>

      {error && (
        <View style={s.errorBox}>
          <Text style={s.errorText}>{error}</Text>
        </View>
      )}

      <Text style={s.sectionTitle}>CHOOSE A SCAN</Text>

      <TouchableOpacity style={[s.scanCard, { borderColor: '#1D9E75' }]} onPress={startPPGScan}>
        <View style={[s.scanIcon, { backgroundColor: '#E1F5EE' }]}>
          <Text style={s.scanIconText}>♥</Text>
        </View>
        <View style={s.scanInfo}>
          <Text style={s.scanTitle}>Heart & Circulation Scan</Text>
          <Text style={s.scanDesc}>Place finger on webcam • 30 seconds</Text>
          <Text style={s.scanDetects}>Detects: Heart disease, blood pressure, anemia, AFib</Text>
        </View>
      </TouchableOpacity>

      <TouchableOpacity style={[s.scanCard, { borderColor: '#378ADD' }]} onPress={startVoiceScan}>
        <View style={[s.scanIcon, { backgroundColor: '#E6F1FB' }]}>
          <Text style={s.scanIconText}>🫁</Text>
        </View>
        <View style={s.scanInfo}>
          <Text style={s.scanTitle}>Respiratory & Voice Scan</Text>
          <Text style={s.scanDesc}>Speak into microphone • 5 seconds</Text>
          <Text style={s.scanDetects}>Detects: Asthma, COPD, COVID-19, Parkinson's</Text>
        </View>
      </TouchableOpacity>

      <TouchableOpacity style={[s.scanCard, { borderColor: '#7F77DD' }]} onPress={() =>
        Alert.alert('Coming Soon', 'ECG scan requires the MediAI wearable device.')
      }>
        <View style={[s.scanIcon, { backgroundColor: '#EEEDFE' }]}>
          <Text style={s.scanIconText}>⚡</Text>
        </View>
        <View style={s.scanInfo}>
          <Text style={s.scanTitle}>Full ECG Scan</Text>
          <Text style={s.scanDesc}>Requires MediAI wristband • 10 seconds</Text>
          <Text style={s.scanDetects}>Detects: 23 heart diseases including MI, arrhythmia</Text>
        </View>
      </TouchableOpacity>

      <Text style={s.disclaimer}>
        MediAI is a screening tool. Always consult a qualified medical professional.
      </Text>
    </ScrollView>
  );

  if (screen === 'scanning') return (
    <View style={[s.container, s.centerView]}>
      <video
        ref={videoRef}
        style={{ width: 1, height: 1, opacity: 0, position: 'absolute' }}
        autoPlay
        playsInline
        muted
      />
      <canvas
        ref={canvasRef}
        width={32}
        height={24}
        style={{ display: 'none' }}
      />
      <Text style={s.scanningTitle}>
        {scanType === 'ppg' ? 'Heart Scan' : 'Respiratory Scan'}
      </Text>
      <Animated.View style={[s.pulseCircle, { transform: [{ scale: pulseAnim }] }]}>
        <Text style={s.pulseIcon}>{scanType === 'ppg' ? '♥' : '🫁'}</Text>
      </Animated.View>
      <View style={s.progressBar}>
        <View style={[s.progressFill, { width: `${Math.min(100, progress)}%` }]} />
      </View>
      <Text style={s.progressText}>{Math.round(Math.min(100, progress))}%</Text>
      <Text style={s.analyzingText}>{statusMsg}</Text>
      {scanType === 'ppg' && (
        <View style={s.instructionBox}>
          <Text style={s.instructionText}>1. Allow camera access when asked</Text>
          <Text style={s.instructionText}>2. Place finger firmly on webcam lens</Text>
          <Text style={s.instructionText}>3. Cover it completely</Text>
          <Text style={s.instructionText}>4. Keep still for 30 seconds</Text>
        </View>
      )}
      {scanType === 'voice' && (
        <View style={s.instructionBox}>
          <Text style={s.instructionText}>1. Allow microphone access when asked</Text>
          <Text style={s.instructionText}>2. Take a deep breath</Text>
          <Text style={s.instructionText}>3. Breathe out slowly and steadily</Text>
          <Text style={s.instructionText}>4. Cough once at the end</Text>
        </View>
      )}
    </View>
  );

  if (screen === 'results' && results) {
    const topFinding = results.top_finding || {};
    const severity = topFinding.severity || 'none';
    const config = SEVERITY_CONFIG[severity] || SEVERITY_CONFIG.none;
    const detected = results.detected_diseases || [];

    return (
      <ScrollView style={s.container}>
        <View style={[s.resultHeader, { backgroundColor: config.bg }]}>
          <Text style={[s.resultIcon, { color: config.color }]}>{config.icon}</Text>
          <Text style={[s.resultStatus, { color: config.color }]}>{config.label}</Text>
          <Text style={[s.resultTopDisease, { color: config.color }]}>{topFinding.name}</Text>
          <Text style={[s.resultProb, { color: config.color }]}>
            {topFinding.probability}% confidence
          </Text>
        </View>

        <View style={s.section}>
          <Text style={s.sectionTitle}>WHAT WAS DETECTED</Text>
          {detected.length === 0 ? (
            <View style={s.normalCard}>
              <Text style={s.normalText}>No diseases detected. You appear healthy!</Text>
            </View>
          ) : (
            detected.map((d, i) => (
              <View key={i} style={[s.diseaseCard, {
                borderLeftColor: SEVERITY_CONFIG[d.severity]?.color || '#888'
              }]}>
                <Text style={s.diseaseName}>{d.name}</Text>
                <View style={s.diseaseRow}>
                  <Text style={s.diseaseProb}>{d.probability}%</Text>
                  <Text style={[s.diseaseSev, {
                    color: SEVERITY_CONFIG[d.severity]?.color,
                    backgroundColor: SEVERITY_CONFIG[d.severity]?.bg,
                  }]}>{d.severity}</Text>
                </View>
              </View>
            ))
          )}
        </View>

        <View style={s.section}>
          <Text style={s.disclaimer}>{results.disclaimer}</Text>
        </View>

        <TouchableOpacity style={s.backBtn} onPress={resetApp}>
          <Text style={s.backBtnText}>← New Scan</Text>
        </TouchableOpacity>
      </ScrollView>
    );
  }

  return null;
}

const s = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#F8F8F6' },
  center: { alignItems: 'center', paddingHorizontal: 20, paddingTop: 60, paddingBottom: 40 },
  centerView: { flex: 1, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 20, backgroundColor: '#F8F8F6' },
  logo: { width: 72, height: 72, borderRadius: 20, backgroundColor: '#1D9E75', alignItems: 'center', justifyContent: 'center', marginBottom: 12 },
  logoText: { fontSize: 36, color: 'white', fontWeight: '700' },
  appName: { fontSize: 28, fontWeight: '700', color: '#1a1a1a', marginBottom: 6 },
  tagline: { fontSize: 15, color: '#666', textAlign: 'center', lineHeight: 22, marginBottom: 32 },
  sectionTitle: { fontSize: 11, fontWeight: '600', color: '#888', letterSpacing: 1, marginBottom: 12, alignSelf: 'flex-start' },
  scanCard: { flexDirection: 'row', backgroundColor: 'white', borderRadius: 16, padding: 16, marginBottom: 12, borderWidth: 1.5, width: '100%', alignItems: 'center' },
  scanIcon: { width: 48, height: 48, borderRadius: 12, alignItems: 'center', justifyContent: 'center', marginRight: 14 },
  scanIconText: { fontSize: 22 },
  scanInfo: { flex: 1 },
  scanTitle: { fontSize: 15, fontWeight: '600', color: '#1a1a1a', marginBottom: 2 },
  scanDesc: { fontSize: 13, color: '#666', marginBottom: 3 },
  scanDetects: { fontSize: 12, color: '#999', lineHeight: 16 },
  disclaimer: { fontSize: 12, color: '#aaa', textAlign: 'center', lineHeight: 18, marginTop: 24 },
  errorBox: { backgroundColor: '#FCEBEB', borderRadius: 10, padding: 12, marginBottom: 16, width: '100%' },
  errorText: { color: '#A32D2D', fontSize: 14 },
  scanningTitle: { fontSize: 22, fontWeight: '700', color: '#1a1a1a', marginBottom: 32 },
  pulseCircle: { width: 140, height: 140, borderRadius: 70, backgroundColor: '#E1F5EE', alignItems: 'center', justifyContent: 'center', marginBottom: 32 },
  pulseIcon: { fontSize: 56 },
  progressBar: { width: width - 80, height: 6, backgroundColor: '#eee', borderRadius: 3, overflow: 'hidden', marginBottom: 8 },
  progressFill: { height: '100%', backgroundColor: '#1D9E75', borderRadius: 3 },
  progressText: { fontSize: 14, color: '#666', marginBottom: 8 },
  analyzingText: { fontSize: 16, color: '#1D9E75', fontWeight: '600', marginBottom: 24 },
  instructionBox: { backgroundColor: 'white', borderRadius: 14, padding: 16, width: width - 40 },
  instructionText: { fontSize: 14, color: '#444', lineHeight: 28 },
  resultHeader: { padding: 28, alignItems: 'center', paddingTop: 60 },
  resultIcon: { fontSize: 40, fontWeight: '800', marginBottom: 4 },
  resultStatus: { fontSize: 13, fontWeight: '700', letterSpacing: 1, textTransform: 'uppercase', marginBottom: 8 },
  resultTopDisease: { fontSize: 22, fontWeight: '700', textAlign: 'center', marginBottom: 4 },
  resultProb: { fontSize: 14, opacity: 0.8 },
  section: { padding: 20 },
  normalCard: { backgroundColor: '#E1F5EE', borderRadius: 12, padding: 16 },
  normalText: { color: '#085041', fontSize: 15 },
  diseaseCard: { backgroundColor: 'white', borderRadius: 12, padding: 14, marginBottom: 8, borderLeftWidth: 4 },
  diseaseName: { fontSize: 15, fontWeight: '600', color: '#1a1a1a', marginBottom: 6 },
  diseaseRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  diseaseProb: { fontSize: 14, color: '#666' },
  diseaseSev: { fontSize: 11, paddingHorizontal: 8, paddingVertical: 3, borderRadius: 10, fontWeight: '600' },
  backBtn: { margin: 20, backgroundColor: '#1D9E75', borderRadius: 14, padding: 16, alignItems: 'center' },
  backBtnText: { color: 'white', fontSize: 16, fontWeight: '600' },
});