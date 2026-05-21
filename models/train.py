"""
MediAI Training Script
Trains the disease detection models on real medical datasets.

Datasets used (all FREE):
- PTB-XL: 21,837 ECG recordings, 71 disease labels (physionet.org)
- MIT-BIH: 48 ECG recordings, arrhythmia labels (physionet.org)
- PhysioNet Challenge datasets

Run this on Google Colab for free GPU:
  !pip install wfdb neurokit2 torch
  !python train.py --signal ecg --epochs 50
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import classification_report, roc_auc_score
from tqdm import tqdm
import argparse
import json

# Add parent to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.neural_networks import ECGModel, PPGModel, VoiceModel
from utils.signal_processor import ECGProcessor, PPGProcessor, VoiceProcessor


# ─── DATASET LOADERS ──────────────────────────────────────────────────────────

class PTBXLDataset(Dataset):
    """
    PTB-XL ECG Dataset — the best public ECG dataset.
    21,837 clinical 12-lead ECGs with expert-annotated labels.
    Download: https://physionet.org/content/ptb-xl/1.0.3/

    After downloading, folder structure should be:
    data/ptbxl/
      records100/   (ECG signal files)
      ptbxl_database.csv
      scp_statements.csv
    """

    ECG_LABEL_MAP = {
        'NORM': 0, 'AFIB': 1, 'STACH': 7, 'SBRAD': 6,
        'MI': 8, 'LBBB': 11, 'RBBB': 12, 'LVH': 15, 'RVH': 16,
        'STTC': 13, 'CD': 14, 'HYP': 15,
    }

    def __init__(self, data_dir='data/ptbxl', split='train'):
        self.data_dir = data_dir
        self.processor = ECGProcessor(sampling_rate=100)
        self.samples = []
        self._load_data(split)

    def _load_data(self, split):
        """Load PTB-XL data. Requires wfdb library."""
        try:
            import wfdb
            import pandas as pd

            csv_path = os.path.join(self.data_dir, 'ptbxl_database.csv')
            if not os.path.exists(csv_path):
                print(f"PTB-XL not found at {self.data_dir}")
                print("Generating synthetic data for development...")
                self._generate_synthetic_data()
                return

            df = pd.read_csv(csv_path, index_col='ecg_id')

            # Split train/val/test (PTB-XL provides official splits)
            if split == 'train':
                df = df[df.strat_fold <= 8]
            elif split == 'val':
                df = df[df.strat_fold == 9]
            else:
                df = df[df.strat_fold == 10]

            print(f"Loading {len(df)} ECG records ({split} split)...")

            for idx, row in tqdm(df.iterrows(), total=len(df)):
                try:
                    # Load ECG signal
                    record_path = os.path.join(self.data_dir, row.filename_lr)
                    record = wfdb.rdrecord(record_path)
                    signal = record.p_signal[:, 0]  # Use lead I

                    # Get label
                    scp_codes = eval(row.scp_codes)
                    label = self._get_label(scp_codes)

                    # Process signal
                    processed = self.processor.process(signal)

                    self.samples.append((processed, label))
                except Exception:
                    continue

            print(f"Loaded {len(self.samples)} samples")

        except ImportError:
            print("wfdb not installed. Using synthetic data.")
            self._generate_synthetic_data()

    def _get_label(self, scp_codes):
        """Map SCP codes to our disease labels."""
        # Multi-label: return the highest-priority label found
        priority = ['MI', 'AFIB', 'LBBB', 'RBBB', 'LVH', 'STACH', 'SBRAD', 'NORM']
        for code in priority:
            if code in scp_codes and scp_codes[code] >= 50:
                return self.ECG_LABEL_MAP.get(code, 0)
        return 0  # Normal

    def _generate_synthetic_data(self, n_samples=2000):
        """
        Generate realistic synthetic ECG data for development/testing.
        Replace with real data for production!
        """
        print("Generating synthetic ECG training data...")
        processor = ECGProcessor()
        np.random.seed(42)

        for i in range(n_samples):
            label = np.random.randint(0, 23)
            t = np.linspace(0, 10, 5000)

            # Base heart rate varies by disease
            hr_map = {0: 70, 1: 100, 6: 45, 7: 120}
            hr = hr_map.get(label, 70) + np.random.normal(0, 5)
            freq = hr / 60

            # Generate synthetic ECG-like signal
            signal = np.zeros(5000)

            # QRS complexes
            for beat_time in np.arange(0, 10, 1 / freq):
                beat_idx = int(beat_time * 500)
                if beat_idx < 4990:
                    # P wave
                    signal[max(0, beat_idx - 40):beat_idx - 20] += 0.2 * np.hanning(20)
                    # QRS
                    signal[max(0, beat_idx - 5):beat_idx + 15] += np.array(
                        [-0.1] * 5 + [1.5] + [-0.3] * 4 + [0.0] * 10
                    )[:20]
                    # T wave
                    signal[beat_idx + 20:beat_idx + 60] += 0.4 * np.hanning(40)

            # Add noise and disease-specific patterns
            signal += np.random.normal(0, 0.05, 5000)

            if label == 1:  # AFib - irregular rhythm
                signal += np.random.normal(0, 0.1, 5000)

            processed = processor.process(signal)
            self.samples.append((processed, label))

        print(f"Generated {len(self.samples)} synthetic samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        signal, label = self.samples[idx]
        return (
            torch.FloatTensor(signal).unsqueeze(0),  # Add channel dim
            torch.LongTensor([label])[0]
        )


# ─── TRAINING ENGINE ──────────────────────────────────────────────────────────

class Trainer:
    """Handles training, validation and saving of models."""

    def __init__(self, model, device, save_dir='models/saved'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': []
        }

    def train(self, train_loader, val_loader, epochs=50, lr=1e-3):
        """Full training loop with validation."""

        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        # Cosine annealing scheduler — reduces LR smoothly
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # Focal loss — handles class imbalance better than CrossEntropy
        criterion = FocalLoss(gamma=2.0)

        best_val_acc = 0
        best_model_path = None

        print(f"\nTraining for {epochs} epochs on {self.device}")
        print("=" * 60)

        for epoch in range(1, epochs + 1):
            # ── Training phase ──
            self.model.train()
            train_loss, train_correct, train_total = 0, 0, 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
            for signals, labels in pbar:
                signals = signals.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(signals)
                loss = criterion(outputs, labels)
                loss.backward()

                # Gradient clipping — prevents exploding gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                optimizer.step()

                train_loss += loss.item()
                preds = outputs.argmax(dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)

                pbar.set_postfix({
                    'loss': f'{train_loss / (train_total / signals.size(0)):.4f}',
                    'acc': f'{train_correct / train_total:.3f}'
                })

            # ── Validation phase ──
            val_loss, val_acc = self.validate(val_loader, criterion)

            scheduler.step()

            # Record history
            epoch_train_loss = train_loss / len(train_loader)
            epoch_train_acc = train_correct / train_total

            self.history['train_loss'].append(epoch_train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(epoch_train_acc)
            self.history['val_acc'].append(val_acc)

            print(f"\nEpoch {epoch}: "
                  f"Train Loss={epoch_train_loss:.4f} Acc={epoch_train_acc:.3f} | "
                  f"Val Loss={val_loss:.4f} Acc={val_acc:.3f}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_name = type(self.model).__name__.lower()
                best_model_path = os.path.join(self.save_dir, f'{model_name}_best.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                }, best_model_path)
                print(f"   New best model saved! Val Acc: {val_acc:.3f}")

        print(f"\nTraining complete. Best val accuracy: {best_val_acc:.3f}")
        print(f"Best model saved to: {best_model_path}")

        # Save training history
        history_path = os.path.join(self.save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        return best_model_path

    def validate(self, val_loader, criterion):
        """Run validation pass."""
        self.model.eval()
        val_loss, correct, total = 0, 0, 0

        with torch.no_grad():
            for signals, labels in val_loader:
                signals = signals.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(signals)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        return val_loss / len(val_loader), correct / total


class FocalLoss(nn.Module):
    """
    Focal Loss — much better than standard CrossEntropy for medical data.
    Focuses training on hard-to-classify samples.
    Prevents the model from just predicting 'Normal' all the time.
    """
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

import torch.nn.functional as F


# ─── MAIN TRAINING ENTRY POINT ────────────────────────────────────────────────

def train_ecg_model(epochs=50, batch_size=64):
    """Train the ECG heart disease detection model."""

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    print("\nLoading PTB-XL ECG dataset...")
    train_dataset = PTBXLDataset(split='train')
    val_dataset = PTBXLDataset(split='val')

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                               shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=0)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")

    # Initialize model
    model = ECGModel(num_classes=23)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    # Train
    trainer = Trainer(model, device)
    best_model_path = trainer.train(train_loader, val_loader, epochs=epochs)

    print(f"\nECG model training complete!")
    print(f"Model saved: {best_model_path}")
    return best_model_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MediAI models')
    parser.add_argument('--signal', default='ecg',
                        choices=['ecg', 'ppg', 'voice'],
                        help='Which signal model to train')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--data_dir', default='data')

    args = parser.parse_args()

    print(f"\nMediAI Training Pipeline")
    print(f"Signal: {args.signal.upper()}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 40)

    if args.signal == 'ecg':
        train_ecg_model(args.epochs, args.batch_size)
    else:
        print(f"Training for {args.signal} coming in next steps!")
