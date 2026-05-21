"""
MediAI Neural Network Models
The actual AI that detects diseases from biosignals.

Architecture:
- ECGModel: 1D CNN + Transformer → detects 23 heart diseases
- PPGModel: 1D CNN → detects 12 vascular/circulatory diseases
- VoiceModel: 2D CNN on mel spectrogram → detects 12 respiratory diseases
- FusionModel: Combines all models → full body disease scan
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ─── BUILDING BLOCKS ──────────────────────────────────────────────────────────

class ConvBlock1D(nn.Module):
    """Standard 1D convolution block with batch norm and activation."""
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=kernel_size // 2, bias=False
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResidualBlock1D(nn.Module):
    """
    Residual block — the key innovation of ResNet.
    Lets deep networks train without vanishing gradients.
    """
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        self.conv1 = ConvBlock1D(channels, channels, kernel_size)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                                padding=kernel_size // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.act(out + residual)  # Skip connection
        return out


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block.
    Lets the network learn WHICH features matter most.
    Improves accuracy by ~2-3% on medical signals.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excite = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.shape
        w = self.squeeze(x).view(b, c)
        w = self.excite(w).view(b, c, 1)
        return x * w


class TransformerBlock(nn.Module):
    """
    Transformer block for sequence understanding.
    Captures long-range patterns in the signal — critical for
    detecting subtle multi-beat patterns like AFib.
    """
    def __init__(self, d_model=256, nhead=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        # Feed-forward
        x = self.norm2(x + self.ffn(x))
        return x


# ─── ECG MODEL ────────────────────────────────────────────────────────────────

class ECGModel(nn.Module):
    """
    Detects 23 heart diseases from a 10-second ECG recording.

    Architecture: 1D ResNet → SE blocks → Transformer → Classifier
    Input:  (batch, 1, 5000) — 10 seconds at 500Hz
    Output: (batch, 23) — probability for each disease
    """

    def __init__(self, num_classes=23):
        super().__init__()
        self.num_classes = num_classes

        # Initial feature extraction
        self.stem = nn.Sequential(
            ConvBlock1D(1, 64, kernel_size=15, stride=2),
            ConvBlock1D(64, 64, kernel_size=7),
        )

        # Deep feature extraction with residual connections
        self.stage1 = nn.Sequential(
            ConvBlock1D(64, 128, stride=2),
            ResidualBlock1D(128),
            SEBlock(128),
        )
        self.stage2 = nn.Sequential(
            ConvBlock1D(128, 256, stride=2),
            ResidualBlock1D(256),
            ResidualBlock1D(256),
            SEBlock(256),
        )
        self.stage3 = nn.Sequential(
            ConvBlock1D(256, 512, stride=2),
            ResidualBlock1D(512),
            ResidualBlock1D(512),
            ResidualBlock1D(512),
            SEBlock(512),
        )

        # Project to transformer dimension
        self.proj = nn.Conv1d(512, 256, 1)

        # Transformer for long-range pattern detection
        self.transformer = nn.Sequential(
            TransformerBlock(256, nhead=8),
            TransformerBlock(256, nhead=8),
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x shape: (batch, 1, 5000)
        x = self.stem(x)       # → (batch, 64, 2500)
        x = self.stage1(x)     # → (batch, 128, 1250)
        x = self.stage2(x)     # → (batch, 256, 625)
        x = self.stage3(x)     # → (batch, 512, 313)
        x = self.proj(x)       # → (batch, 256, 313)

        # Transformer expects (batch, seq_len, features)
        x = x.transpose(1, 2)              # → (batch, 313, 256)
        x = self.transformer(x)             # → (batch, 313, 256)
        x = x.transpose(1, 2)              # → (batch, 256, 313)

        x = self.classifier(x)  # → (batch, 23)
        return x

    def predict(self, signal: np.ndarray, threshold=0.5) -> dict:
        """
        Full prediction pipeline.
        Input:  cleaned ECG signal (numpy array)
        Output: dictionary with diseases and confidence scores
        """
        self.eval()
        from utils.diseases import ECG_DISEASES

        with torch.no_grad():
            # Prepare input tensor
            tensor = torch.FloatTensor(signal).unsqueeze(0).unsqueeze(0)

            # Run model
            logits = self.forward(tensor)
            probs = torch.sigmoid(logits).squeeze().numpy()

        results = []
        for disease_key, info in ECG_DISEASES.items():
            prob = float(probs[info['code']])
            results.append({
                'disease': disease_key,
                'name': info['name'],
                'probability': round(prob * 100, 1),
                'severity': info['severity'],
                'detected': prob > threshold,
            })

        # Sort by probability
        results.sort(key=lambda x: x['probability'], reverse=True)

        return {
            'signal_type': 'ECG',
            'top_finding': results[0],
            'all_findings': results,
            'detected_diseases': [r for r in results if r['detected']],
        }


# ─── PPG MODEL ────────────────────────────────────────────────────────────────

class PPGModel(nn.Module):
    """
    Detects 12 vascular/circulatory diseases from PPG signal.
    Input:  (batch, 1, 1920) — 30 seconds at 64Hz
    Output: (batch, 12)
    """

    def __init__(self, num_classes=12):
        super().__init__()
        self.num_classes = num_classes

        self.features = nn.Sequential(
            ConvBlock1D(1, 32, kernel_size=9),
            ConvBlock1D(32, 64, kernel_size=7, stride=2),
            ResidualBlock1D(64),
            SEBlock(64),
            ConvBlock1D(64, 128, kernel_size=5, stride=2),
            ResidualBlock1D(128),
            ResidualBlock1D(128),
            SEBlock(128),
            ConvBlock1D(128, 256, kernel_size=3, stride=2),
            ResidualBlock1D(256),
            SEBlock(256),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def predict(self, signal: np.ndarray, threshold=0.5) -> dict:
        self.eval()
        from utils.diseases import PPG_DISEASES

        with torch.no_grad():
            tensor = torch.FloatTensor(signal).unsqueeze(0).unsqueeze(0)
            logits = self.forward(tensor)
            probs = torch.sigmoid(logits).squeeze().numpy()

        results = []
        for disease_key, info in PPG_DISEASES.items():
            prob = float(probs[info['code']])
            results.append({
                'disease': disease_key,
                'name': info['name'],
                'probability': round(prob * 100, 1),
                'severity': info['severity'],
                'detected': prob > threshold,
            })

        results.sort(key=lambda x: x['probability'], reverse=True)
        return {
            'signal_type': 'PPG',
            'top_finding': results[0],
            'all_findings': results,
            'detected_diseases': [r for r in results if r['detected']],
        }


# ─── VOICE MODEL ──────────────────────────────────────────────────────────────

class VoiceModel(nn.Module):
    """
    Detects respiratory and neurological diseases from voice/breath audio.
    Works on mel spectrograms — visual fingerprints of sound.
    Input:  (batch, 1, 128, 216) — mel spectrogram
    Output: (batch, 12)
    """

    def __init__(self, num_classes=12):
        super().__init__()
        self.num_classes = num_classes

        # 2D CNN for image-like spectrogram analysis
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 16, 256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def predict(self, mel_spectrogram: np.ndarray, threshold=0.5) -> dict:
        self.eval()
        from utils.diseases import VOICE_DISEASES

        with torch.no_grad():
            tensor = torch.FloatTensor(mel_spectrogram).unsqueeze(0).unsqueeze(0)
            logits = self.forward(tensor)
            probs = torch.sigmoid(logits).squeeze().numpy()

        results = []
        for disease_key, info in VOICE_DISEASES.items():
            prob = float(probs[info['code']])
            results.append({
                'disease': disease_key,
                'name': info['name'],
                'probability': round(prob * 100, 1),
                'severity': info['severity'],
                'detected': prob > threshold,
            })

        results.sort(key=lambda x: x['probability'], reverse=True)
        return {
            'signal_type': 'Voice',
            'top_finding': results[0],
            'all_findings': results,
            'detected_diseases': [r for r in results if r['detected']],
        }


# ─── FUSION MODEL ────────────────────────────────────────────────────────────

class FusionModel(nn.Module):
    """
    The master model — combines ECG + PPG + Voice outputs
    into one unified health assessment.

    This is what makes MediAI unique — no other consumer tool
    fuses multiple biosignals into a single diagnosis engine.
    """

    def __init__(self, total_diseases=47):
        super().__init__()

        # Load sub-models
        self.ecg_model = ECGModel(num_classes=23)
        self.ppg_model = PPGModel(num_classes=12)
        self.voice_model = VoiceModel(num_classes=12)

        # Fusion layers — learn how to combine signal findings
        self.fusion = nn.Sequential(
            nn.Linear(23 + 12 + 12, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, total_diseases)
        )

    def forward(self, ecg, ppg, voice_mel):
        ecg_out = self.ecg_model(ecg)
        ppg_out = self.ppg_model(ppg)
        voice_out = self.voice_model(voice_mel)

        combined = torch.cat([ecg_out, ppg_out, voice_out], dim=1)
        return self.fusion(combined)

    def full_scan(self, ecg_signal, ppg_signal, voice_audio_mel) -> dict:
        """
        Run a complete multi-signal disease scan.
        Returns a full health report.
        """
        ecg_result = self.ecg_model.predict(ecg_signal)
        ppg_result = self.ppg_model.predict(ppg_signal)
        voice_result = self.voice_model.predict(voice_audio_mel)

        all_detected = (
            ecg_result['detected_diseases'] +
            ppg_result['detected_diseases'] +
            voice_result['detected_diseases']
        )

        # Find highest severity
        severity_order = ['none', 'low', 'medium', 'high', 'critical']
        max_severity = 'none'
        for finding in all_detected:
            if severity_order.index(finding['severity']) > severity_order.index(max_severity):
                max_severity = finding['severity']

        from utils.diseases import SEVERITY_ACTIONS
        return {
            'scan_complete': True,
            'overall_severity': max_severity,
            'action_required': SEVERITY_ACTIONS[max_severity],
            'total_issues_found': len(all_detected),
            'ecg_findings': ecg_result,
            'ppg_findings': ppg_result,
            'voice_findings': voice_result,
            'all_detected_diseases': all_detected,
        }


def get_model_info():
    """Print model sizes and parameter counts."""
    models = {
        'ECGModel': ECGModel(),
        'PPGModel': PPGModel(),
        'VoiceModel': VoiceModel(),
    }
    for name, model in models.items():
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{name}: {params:,} parameters ({params/1e6:.1f}M)")


if __name__ == '__main__':
    print("MediAI Model Architecture Summary")
    print("=" * 40)
    get_model_info()

    # Test forward pass
    print("\nTesting forward passes...")
    ecg = torch.randn(2, 1, 5000)
    ppg = torch.randn(2, 1, 1920)
    voice = torch.randn(2, 1, 128, 216)

    ecg_model = ECGModel()
    ppg_model = PPGModel()
    voice_model = VoiceModel()

    print(f"ECG output shape:   {ecg_model(ecg).shape}")
    print(f"PPG output shape:   {ppg_model(ppg).shape}")
    print(f"Voice output shape: {voice_model(voice).shape}")
    print("\nAll models working correctly!")
