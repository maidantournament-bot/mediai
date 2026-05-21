"""
MediAI Signal Processor
Cleans, normalizes and prepares raw biosignals for the AI models.
Works with ECG, PPG, EEG, voice, and temperature data.
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
import warnings
warnings.filterwarnings('ignore')


class ECGProcessor:
    """
    Processes raw ECG waveform data.
    Input:  raw ECG signal (array of voltage readings)
    Output: clean, normalized signal ready for the AI model
    """

    def __init__(self, sampling_rate=500):
        self.fs = sampling_rate  # Hz — how many readings per second
        self.target_length = 5000  # 10 seconds at 500Hz

    def process(self, raw_signal: np.ndarray) -> np.ndarray:
        """Full processing pipeline for one ECG recording."""
        signal_data = np.array(raw_signal, dtype=np.float64)

        # Step 1: Remove baseline wander (slow drift)
        signal_data = self._remove_baseline(signal_data)

        # Step 2: Remove powerline noise (50Hz/60Hz electrical interference)
        signal_data = self._remove_powerline_noise(signal_data)

        # Step 3: Remove high-frequency noise (muscle artifacts)
        signal_data = self._bandpass_filter(signal_data, 0.5, 45)

        # Step 4: Normalize to [-1, 1] range
        signal_data = self._normalize(signal_data)

        # Step 5: Standardize length (pad or truncate to 10 seconds)
        signal_data = self._standardize_length(signal_data, self.target_length)

        return signal_data.astype(np.float32)

    def _remove_baseline(self, sig):
        """Remove slow baseline wander using high-pass filter."""
        b, a = signal.butter(4, 0.5 / (self.fs / 2), btype='high')
        return signal.filtfilt(b, a, sig)

    def _remove_powerline_noise(self, sig):
        """Remove 50Hz and 60Hz power line interference."""
        for freq in [50, 60]:
            b, a = signal.iirnotch(freq, 30, self.fs)
            sig = signal.filtfilt(b, a, sig)
        return sig

    def _bandpass_filter(self, sig, low, high):
        """Keep only medically relevant frequency range."""
        nyq = self.fs / 2
        b, a = signal.butter(4, [low / nyq, high / nyq], btype='band')
        return signal.filtfilt(b, a, sig)

    def _normalize(self, sig):
        """Normalize signal to zero mean, unit variance."""
        if np.std(sig) == 0:
            return sig
        return (sig - np.mean(sig)) / np.std(sig)

    def _standardize_length(self, sig, target_len):
        """Make all signals exactly the same length."""
        if len(sig) > target_len:
            return sig[:target_len]
        elif len(sig) < target_len:
            pad_width = target_len - len(sig)
            return np.pad(sig, (0, pad_width), mode='edge')
        return sig

    def extract_features(self, processed_signal: np.ndarray) -> dict:
        """
        Extract human-readable features from ECG.
        These help explain WHY the AI made its diagnosis.
        """
        features = {}

        # Heart rate
        # Find R-peaks (the tall spikes in ECG)
        peaks, _ = signal.find_peaks(
            processed_signal,
            height=0.5,
            distance=int(self.fs * 0.4)  # min 400ms between beats
        )

        if len(peaks) > 1:
            rr_intervals = np.diff(peaks) / self.fs  # in seconds
            features['heart_rate'] = round(60 / np.mean(rr_intervals))
            features['heart_rate_variability'] = round(np.std(rr_intervals) * 1000, 1)  # ms
            features['rr_mean'] = round(np.mean(rr_intervals) * 1000, 1)  # ms
            features['rr_std'] = round(np.std(rr_intervals) * 1000, 1)

            # Rhythm irregularity (key for AFib detection)
            rr_diff = np.abs(np.diff(rr_intervals))
            features['rhythm_irregularity'] = round(float(np.mean(rr_diff) * 1000), 1)

            # QRS duration estimate
            features['qrs_count'] = len(peaks)
        else:
            features['heart_rate'] = 0
            features['heart_rate_variability'] = 0
            features['rhythm_irregularity'] = 0
            features['qrs_count'] = 0

        # Signal quality score
        features['signal_quality'] = self._signal_quality(processed_signal)

        # Frequency domain features
        freqs = fftfreq(len(processed_signal), 1 / self.fs)
        fft_vals = np.abs(fft(processed_signal))
        pos_mask = freqs > 0

        lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
        hf_mask = (freqs >= 0.15) & (freqs <= 0.4)

        lf_power = np.sum(fft_vals[lf_mask] ** 2)
        hf_power = np.sum(fft_vals[hf_mask] ** 2)

        features['lf_hf_ratio'] = round(lf_power / (hf_power + 1e-10), 3)

        return features

    def _signal_quality(self, sig):
        """Score signal quality 0-100."""
        noise_level = np.std(np.diff(sig))
        signal_level = np.std(sig)
        snr = signal_level / (noise_level + 1e-10)
        quality = min(100, max(0, int((snr / 5) * 100)))
        return quality


class PPGProcessor:
    """
    Processes raw PPG (photoplethysmography) signal.
    This is what smartwatches and pulse oximeters read.
    The phone camera can also capture this from a fingertip.
    """

    def __init__(self, sampling_rate=64):
        self.fs = sampling_rate
        self.target_length = 1920  # 30 seconds at 64Hz

    def process(self, raw_signal: np.ndarray) -> np.ndarray:
        sig = np.array(raw_signal, dtype=np.float64)
        sig = self._bandpass_filter(sig, 0.5, 8.0)
        sig = self._normalize(sig)
        sig = self._standardize_length(sig, self.target_length)
        return sig.astype(np.float32)

    def _bandpass_filter(self, sig, low, high):
        nyq = self.fs / 2
        b, a = signal.butter(4, [low / nyq, high / nyq], btype='band')
        return signal.filtfilt(b, a, sig)

    def _normalize(self, sig):
        if np.std(sig) == 0:
            return sig
        return (sig - np.mean(sig)) / np.std(sig)

    def _standardize_length(self, sig, target_len):
        if len(sig) > target_len:
            return sig[:target_len]
        pad_width = target_len - len(sig)
        return np.pad(sig, (0, pad_width), mode='edge')

    def extract_features(self, processed_signal: np.ndarray) -> dict:
        features = {}

        peaks, _ = signal.find_peaks(
            processed_signal,
            height=0.1,
            distance=int(self.fs * 0.4)
        )

        if len(peaks) > 1:
            rr_intervals = np.diff(peaks) / self.fs
            features['pulse_rate'] = round(60 / np.mean(rr_intervals))
            features['pulse_variability'] = round(np.std(rr_intervals) * 1000, 1)

            # Pulse amplitude (blood volume indicator)
            amplitudes = [processed_signal[p] for p in peaks]
            features['pulse_amplitude_mean'] = round(float(np.mean(amplitudes)), 3)
            features['pulse_amplitude_std'] = round(float(np.std(amplitudes)), 3)

            # Perfusion index (circulation quality)
            features['perfusion_index'] = round(
                float(np.mean(amplitudes) / (np.max(processed_signal) + 1e-10)), 4
            )
        else:
            features['pulse_rate'] = 0
            features['pulse_variability'] = 0
            features['pulse_amplitude_mean'] = 0
            features['perfusion_index'] = 0

        return features


class VoiceProcessor:
    """
    Processes audio signals for respiratory and neurological disease detection.
    Uses the phone microphone. 5-second recording is enough.
    """

    def __init__(self, sampling_rate=22050):
        self.fs = sampling_rate
        self.target_length = self.fs * 5  # 5 seconds

    def process(self, raw_audio: np.ndarray) -> np.ndarray:
        audio = np.array(raw_audio, dtype=np.float64)

        # Normalize
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))

        # Remove DC offset
        audio = audio - np.mean(audio)

        # Standardize length
        audio = self._standardize_length(audio, self.target_length)

        return audio.astype(np.float32)

    def _standardize_length(self, sig, target_len):
        if len(sig) > target_len:
            return sig[:target_len]
        pad_width = target_len - len(sig)
        return np.pad(sig, (0, pad_width), mode='constant')

    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert audio to mel spectrogram — a visual fingerprint of sound.
        This is what the CNN model actually analyzes.
        Shape: (128, 216) — 128 frequency bands x 216 time frames
        """
        # STFT (Short Time Fourier Transform)
        n_fft = 2048
        hop_length = 512
        n_mels = 128

        # Compute STFT
        f, t, Zxx = signal.stft(audio, self.fs, nperseg=n_fft, noverlap=n_fft - hop_length)

        # Convert to mel scale
        magnitude = np.abs(Zxx)

        # Create mel filterbank
        mel_filters = self._mel_filterbank(n_mels, n_fft, self.fs)
        mel_spec = np.dot(mel_filters, magnitude)

        # Convert to log scale (decibels)
        log_mel = np.log(mel_spec + 1e-10)

        # Normalize
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-10)

        # Resize to fixed shape
        target_frames = 216
        if log_mel.shape[1] > target_frames:
            log_mel = log_mel[:, :target_frames]
        else:
            pad = target_frames - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0, 0), (0, pad)))

        return log_mel.astype(np.float32)

    def _mel_filterbank(self, n_mels, n_fft, sr):
        """Create mel-scale filterbank matrix."""
        n_freqs = n_fft // 2 + 1
        fmin, fmax = 0.0, sr / 2.0

        # Convert to mel scale
        def hz_to_mel(hz): return 2595 * np.log10(1 + hz / 700)
        def mel_to_hz(mel): return 700 * (10 ** (mel / 2595) - 1)

        mel_min = hz_to_mel(fmin)
        mel_max = hz_to_mel(fmax)
        mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_points = mel_to_hz(mel_points)

        bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

        filterbank = np.zeros((n_mels, n_freqs))
        for m in range(1, n_mels + 1):
            f_m_minus = bin_points[m - 1]
            f_m = bin_points[m]
            f_m_plus = bin_points[m + 1]

            for k in range(f_m_minus, f_m):
                if f_m != f_m_minus:
                    filterbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
            for k in range(f_m, f_m_plus):
                if f_m_plus != f_m:
                    filterbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

        return filterbank


class TemperatureProcessor:
    """
    Processes body temperature readings.
    Simple but still needs normalization and context.
    """

    NORMAL_MIN = 36.1
    NORMAL_MAX = 37.2

    def process(self, temp_celsius: float, age: int = 30, time_of_day: str = "morning") -> dict:
        features = {
            'temperature': temp_celsius,
            'deviation_from_normal': round(temp_celsius - 36.6, 2),
            'is_fever': temp_celsius >= 37.5,
            'is_hypothermia': temp_celsius < 35.0,
            'fever_grade': self._grade_fever(temp_celsius),
            'age': age,
            'time_of_day': time_of_day,
            'normalized_temp': (temp_celsius - 36.6) / 1.5,
        }
        return features

    def _grade_fever(self, temp):
        if temp < 37.5: return "none"
        elif temp < 38.0: return "low"
        elif temp < 39.0: return "moderate"
        elif temp < 40.0: return "high"
        else: return "very_high"
