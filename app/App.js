/**
 * MediAI Mobile App
 * React Native - works on iOS and Android
 *
 * Features:
 * - PPG scanning using phone camera (finger on lens)
 * - Voice/breath analysis using microphone
 * - Real-time disease detection results
 * - Full health report with severity levels
 *
 * Setup:
 *   npx create-expo-app MediAI
 *   cd MediAI
 *   npm install axios react-native-camera expo-av
 *   Replace App.js with this file
 */

import React, { useState, useRef, useEffect } from 'react';
import {
  View, Text, TouchableOpacity, ScrollView,
  StyleSheet, Alert, ActivityIndicator,
  Animated, Dimensions, Platform
} from 'react-native';

const { width } = Dimensions.get('window');

// ─── CONFIG ──────────────────────────────────────────────────────────────────
const API_BASE = 'http://YOUR_SERVER_IP:8000'; // Change to your server IP

const SEVERITY_CONFIG = {
  none:     { color: '#1D9E75', bg: '#E1F5EE', label: 'Healthy',   icon: '✓' },
  low:      { color: '#639922', bg: '#EAF3DE', label: 'Monitor',   icon: '◎' },
  medium:   { color: '#BA7517', bg: '#FAEEDA', label: 'See Doctor',icon: '!' },
  high:     { color: '#D85A30', bg: '#FAECE7', label: 'Urgent',    icon: '!!' },
  critical: { color: '#E24B4A', bg: '#FCEBEB', label: 'Emergency', icon: '⚠' },
};

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
export default function App() {
  const [screen, setScreen] = useState('home'); // home | scanning | results
  const [scanType, setScanType] = useState(null);
  const [isScanning, setIsScanning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const progressAnim = useRef(new Animated.Value(0)).current;
  const pulseAnim = useRef(new Animated.Value(1)).current;

  // Pulse animation during scan
  useEffect(() => {
    if (isScanning) {
      Animated.loop(
        Animated.sequence([
          Animated.timing(pulseAnim, { toValue: 1.15, duration: 600, useNativeDriver: true }),
          Animated.timing(pulseAnim, { toValue: 1.0, duration: 600, useNativeDriver: true }),
        ])
      ).start();
    } else {
      pulseAnim.setValue(1);
    }
  }, [isScanning]);

  // ── Simulate PPG scan from phone camera ──
  const startPPGScan = async () => {
    setIsScanning(true);
    setScreen('scanning');
    setScanType('ppg');
    setProgress(0);

    // In real app: use Camera API to read RGB values from finger
    // Here we simulate the 30-second capture
    const duration = 30; // seconds
    const interval = setInterval(() => {
      setProgress(prev => {
        if (prev >= 100) {
          clearInterval(interval);
          return 100;
        }
        return prev + (100 / (duration * 10));
      });
    }, 100);

    // Simulate signal capture
    await new Promise(resolve => setTimeout(resolve, 3000)); // 3 sec demo

    clearInterval(interval);
    setProgress(100);
    await analyzePPG();
  };

  // ── Simulate voice/breath scan ──
  const startVoiceScan = async () => {
    setIsScanning(true);
    setScreen('scanning');
    setScanType('voice');
    setProgress(0);

    // In real app: use Audio API to record from microphone
    const interval = setInterval(() => {
      setProgress(prev => Math.min(100, prev + 5));
    }, 250);

    await new Promise(resolve => setTimeout(resolve, 5000)); // 5 sec demo

    clearInterval(interval);
    setProgress(100);
    await analyzeVoice();
  };

  // ── Send PPG data to API ──
  const analyzePPG = async () => {
    try {
      // Generate demo PPG signal (replace with real camera data)
      const ppgSignal = generateDemoPPG();

      const response = await fetch(`${API_BASE}/analyze/ppg`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          signal: ppgSignal,
          sampling_rate: 64,
        }),
      });

      const data = await response.json();
      setResults(data);
      setScreen('results');
    } catch (err) {
      setError('Could not connect to server. Check your connection.');
      setScreen('home');
    } finally {
      setIsScanning(false);
    }
  };

  // ── Send voice data to API ──
  const analyzeVoice = async () => {
    try {
      const audioData = generateDemoAudio();

      const response = await fetch(`${API_BASE}/analyze/voice`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          audio_data: audioData,
          sampling_rate: 22050,
        }),
      });

      const data = await response.json();
      setResults(data);
      setScreen('results');
    } catch (err) {
      setError('Could not connect to server.');
      setScreen('home');
    } finally {
      setIsScanning(false);
    }
  };

  // ── Screens ──
  if (screen === 'home') return <HomeScreen
    onPPGScan={startPPGScan}
    onVoiceScan={startVoiceScan}
    error={error}
  />;

  if (screen === 'scanning') return <ScanningScreen
    scanType={scanType}
    progress={progress}
    pulseAnim={pulseAnim}
  />;

  if (screen === 'results') return <ResultsScreen
    results={results}
    onBack={() => { setScreen('home'); setResults(null); setError(null); }}
  />;
}

// ─── HOME SCREEN ──────────────────────────────────────────────────────────────
function HomeScreen({ onPPGScan, onVoiceScan, error }) {
  return (
    <ScrollView style={s.container} contentContainerStyle={s.center}>
      <View style={s.logo}>
        <Text style={s.logoText}>M</Text>
      </View>
      <Text style={s.appName}>MediAI</Text>
      <Text style={s.tagline}>AI-powered disease detection{'\n'}from your body's signals</Text>

      {error && (
        <View style={s.errorBox}>
          <Text style={s.errorText}>{error}</Text>
        </View>
      )}

      <Text style={s.sectionTitle}>Choose a scan</Text>

      <TouchableOpacity style={[s.scanCard, { borderColor: '#1D9E75' }]} onPress={onPPGScan}>
        <View style={[s.scanIcon, { backgroundColor: '#E1F5EE' }]}>
          <Text style={s.scanIconText}>♥</Text>
        </View>
        <View style={s.scanInfo}>
          <Text style={s.scanTitle}>Heart & Circulation Scan</Text>
          <Text style={s.scanDesc}>Place finger on camera lens • 30 seconds</Text>
          <Text style={s.scanDetects}>Detects: Heart disease, blood pressure, anemia, AFib</Text>
        </View>
      </TouchableOpacity>

      <TouchableOpacity style={[s.scanCard, { borderColor: '#378ADD' }]} onPress={onVoiceScan}>
        <View style={[s.scanIcon, { backgroundColor: '#E6F1FB' }]}>
          <Text style={s.scanIconText}>🫁</Text>
        </View>
        <View style={s.scanInfo}>
          <Text style={s.scanTitle}>Respiratory & Voice Scan</Text>
          <Text style={s.scanDesc}>Breathe normally into microphone • 5 seconds</Text>
          <Text style={s.scanDetects}>Detects: Asthma, COPD, COVID-19, Parkinson's</Text>
        </View>
      </TouchableOpacity>

      <TouchableOpacity style={[s.scanCard, { borderColor: '#7F77DD' }]} onPress={() =>
        Alert.alert('Coming Soon', 'ECG scan requires the MediAI wearable device ($25). Pre-order at mediai.app')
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
        MediAI is a screening tool. Always consult a qualified medical professional for diagnosis and treatment.
      </Text>
    </ScrollView>
  );
}

// ─── SCANNING SCREEN ──────────────────────────────────────────────────────────
function ScanningScreen({ scanType, progress, pulseAnim }) {
  const instructions = {
    ppg: [
      '1. Place your fingertip firmly over the camera lens',
      '2. Keep your finger still — any movement affects accuracy',
      '3. Apply gentle pressure',
      '4. Stay still for 30 seconds',
    ],
    voice: [
      '1. Hold phone 15cm from your mouth',
      '2. Take a deep breath',
      '3. Breathe out slowly and steadily',
      '4. Try to cough once at the end',
    ],
  };

  return (
    <View style={[s.container, s.center]}>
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

      <Text style={s.analyzingText}>
        {progress < 50 ? 'Capturing signal...' : 'Analyzing with AI...'}
      </Text>

      <View style={s.instructionBox}>
        {(instructions[scanType] || []).map((inst, i) => (
          <Text key={i} style={s.instructionText}>{inst}</Text>
        ))}
      </View>
    </View>
  );
}

// ─── RESULTS SCREEN ───────────────────────────────────────────────────────────
function ResultsScreen({ results, onBack }) {
  if (!results) return null;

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
        <Text style={s.sectionTitle}>What was detected</Text>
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

      {results.features && (
        <View style={s.section}>
          <Text style={s.sectionTitle}>Signal measurements</Text>
          {Object.entries(results.features).slice(0, 6).map(([key, val]) => (
            <View key={key} style={s.featureRow}>
              <Text style={s.featureKey}>{key.replace(/_/g, ' ')}</Text>
              <Text style={s.featureVal}>{String(val)}</Text>
            </View>
          ))}
        </View>
      )}

      <View style={s.section}>
        <Text style={s.disclaimer}>{results.disclaimer}</Text>
      </View>

      <TouchableOpacity style={s.backBtn} onPress={onBack}>
        <Text style={s.backBtnText}>← New Scan</Text>
      </TouchableOpacity>
    </ScrollView>
  );
}

// ─── DEMO DATA GENERATORS ─────────────────────────────────────────────────────
function generateDemoPPG() {
  const samples = [];
  const fs = 64;
  const duration = 30;
  for (let i = 0; i < fs * duration; i++) {
    const t = i / fs;
    const hr = 72;
    const val = Math.sin(2 * Math.PI * (hr / 60) * t) +
      0.3 * Math.sin(4 * Math.PI * (hr / 60) * t) +
      0.05 * (Math.random() - 0.5);
    samples.push(val);
  }
  return samples;
}

function generateDemoAudio() {
  const samples = [];
  const fs = 22050;
  const duration = 5;
  for (let i = 0; i < fs * duration; i++) {
    const t = i / fs;
    const val = 0.3 * Math.sin(2 * Math.PI * 200 * t) +
      0.1 * Math.sin(2 * Math.PI * 400 * t) +
      0.05 * (Math.random() - 0.5);
    samples.push(val);
  }
  return samples;
}

// ─── STYLES ───────────────────────────────────────────────────────────────────
const s = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#F8F8F6' },
  center: { alignItems: 'center', paddingHorizontal: 20, paddingTop: 60, paddingBottom: 40 },
  logo: { width: 72, height: 72, borderRadius: 20, backgroundColor: '#1D9E75', alignItems: 'center', justifyContent: 'center', marginBottom: 12 },
  logoText: { fontSize: 36, color: 'white', fontWeight: '700' },
  appName: { fontSize: 28, fontWeight: '700', color: '#1a1a1a', marginBottom: 6 },
  tagline: { fontSize: 15, color: '#666', textAlign: 'center', lineHeight: 22, marginBottom: 32 },
  sectionTitle: { fontSize: 13, fontWeight: '600', color: '#888', letterSpacing: 1, textTransform: 'uppercase', marginBottom: 12, alignSelf: 'flex-start' },
  scanCard: { flexDirection: 'row', backgroundColor: 'white', borderRadius: 16, padding: 16, marginBottom: 12, borderWidth: 1.5, width: '100%', alignItems: 'center' },
  scanIcon: { width: 48, height: 48, borderRadius: 12, alignItems: 'center', justifyContent: 'center', marginRight: 14 },
  scanIconText: { fontSize: 22 },
  scanInfo: { flex: 1 },
  scanTitle: { fontSize: 15, fontWeight: '600', color: '#1a1a1a', marginBottom: 2 },
  scanDesc: { fontSize: 13, color: '#666', marginBottom: 3 },
  scanDetects: { fontSize: 12, color: '#999', lineHeight: 16 },
  disclaimer: { fontSize: 12, color: '#aaa', textAlign: 'center', lineHeight: 18, marginTop: 24, paddingHorizontal: 20 },
  errorBox: { backgroundColor: '#FCEBEB', borderRadius: 10, padding: 12, marginBottom: 16, width: '100%' },
  errorText: { color: '#A32D2D', fontSize: 14 },
  scanningTitle: { fontSize: 22, fontWeight: '700', color: '#1a1a1a', marginBottom: 32, marginTop: 60 },
  pulseCircle: { width: 140, height: 140, borderRadius: 70, backgroundColor: '#E1F5EE', alignItems: 'center', justifyContent: 'center', marginBottom: 32 },
  pulseIcon: { fontSize: 56 },
  progressBar: { width: width - 80, height: 6, backgroundColor: '#eee', borderRadius: 3, overflow: 'hidden', marginBottom: 8 },
  progressFill: { height: '100%', backgroundColor: '#1D9E75', borderRadius: 3 },
  progressText: { fontSize: 14, color: '#666', marginBottom: 8 },
  analyzingText: { fontSize: 16, color: '#1D9E75', fontWeight: '600', marginBottom: 24 },
  instructionBox: { backgroundColor: 'white', borderRadius: 14, padding: 16, width: width - 40 },
  instructionText: { fontSize: 14, color: '#444', lineHeight: 24 },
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
  featureRow: { flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 8, borderBottomWidth: 0.5, borderBottomColor: '#eee' },
  featureKey: { fontSize: 14, color: '#666', textTransform: 'capitalize' },
  featureVal: { fontSize: 14, fontWeight: '500', color: '#1a1a1a' },
  backBtn: { margin: 20, backgroundColor: '#1D9E75', borderRadius: 14, padding: 16, alignItems: 'center' },
  backBtnText: { color: 'white', fontSize: 16, fontWeight: '600' },
});
