"""
===============================================================================
ML-Based Spectrum Occupancy Prediction for Cognitive Radio Networks
===============================================================================
Name    : Kavya Singhal
Roll No : 2401020194
Subject : Machine Learning for Signal Processing (MLSP) -- PBL

Dataset       : Synthetic Cognitive Radio Spectrum Dataset (generated in-code)
Signal Proc.  : 1) Butterworth Bandpass Filter  2) Wavelet Denoising (DWT)
ML Models     : 1) Random Forest Classifier     2) LSTM Neural Network
Metrics       : Accuracy, Precision, Recall, F1-Score, ROC-AUC
===============================================================================
"""

# --- Imports --------
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis
import pywt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, precision_recall_curve)
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

# --- Reproducibility 
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# --- Output directory 
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mlsp_results')
os.makedirs(OUT_DIR, exist_ok=True)

# --- Plot style 
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except Exception:
    plt.style.use('ggplot')

COLORS = {'rf': '#2196F3', 'lstm': '#FF5722', 'raw': '#FF6B6B',
          'filtered': '#4ECDC4', 'denoised': '#45B7D1'}


#  SECTION 1 -- SYNTHETIC DATA GENERATION

def generate_spectrum_data(n_time_slots=10000, n_channels=8, snr_db=5,
                           samples_per_slot=128, p_on_on=0.8, p_off_off=0.7):
    """
    Generate synthetic cognitive-radio spectrum data.

    Uses a 2-state Markov chain for primary-user (PU) ON/OFF activity,
    BPSK modulation for ON states, AWGN noise, and Rayleigh fading.

    Returns
    -------
    raw_signals : ndarray (n_time_slots, n_channels, samples_per_slot)
    labels      : ndarray (n_time_slots, n_channels)  -- 1=Occupied, 0=Idle
    """
    print("  > Generating PU traffic with Markov chain ...")
    labels = np.zeros((n_time_slots, n_channels), dtype=int)

    for ch in range(n_channels):
        state = np.random.choice([0, 1])
        for t in range(n_time_slots):
            labels[t, ch] = state
            r = np.random.rand()
            if state == 1:
                state = 1 if r < p_on_on else 0
            else:
                state = 0 if r < p_off_off else 1

    print("  > Generating modulated signals + noise + fading ...")
    noise_power = 1.0
    signal_power = noise_power * 10 ** (snr_db / 10)

    raw_signals = np.zeros((n_time_slots, n_channels, samples_per_slot))

    for t in range(n_time_slots):
        for ch in range(n_channels):
            noise = np.sqrt(noise_power) * np.random.randn(samples_per_slot)
            if labels[t, ch] == 1:
                # BPSK symbols
                symbols = np.random.choice([-1, 1], size=samples_per_slot)
                sig = np.sqrt(signal_power) * symbols
                # Rayleigh fading
                h = np.abs(np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
                sig = h * sig
            else:
                sig = np.zeros(samples_per_slot)
            raw_signals[t, ch] = sig + noise

    occ = labels.sum()
    total = labels.size
    print(f"  > Class distribution -> Occupied: {occ} ({occ/total*100:.1f}%)  "
          f"Idle: {total-occ} ({(total-occ)/total*100:.1f}%)")
    return raw_signals, labels


#  SECTION 2 -- SIGNAL PROCESSING TECHNIQUE 1 : BUTTERWORTH BANDPASS FILTER
def apply_butterworth_filter(signal_data, fs=1000, lowcut=50, highcut=400, order=4):
    """
    Apply a Butterworth bandpass filter to every time-slot / channel.

    Returns
    -------
    filtered : ndarray, same shape as signal_data
    """
    nyq = fs / 2.0
    low = lowcut / nyq
    high = highcut / nyq
    b, a = sp_signal.butter(order, [low, high], btype='band')

    n_slots, n_ch, n_samp = signal_data.shape
    filtered = np.zeros_like(signal_data)
    for t in range(n_slots):
        for ch in range(n_ch):
            filtered[t, ch] = sp_signal.filtfilt(b, a, signal_data[t, ch])

    # -- Plot: frequency response --
    w, h_resp = sp_signal.freqz(b, a, worN=2000, fs=fs)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    ax.plot(w, 20 * np.log10(np.abs(h_resp) + 1e-12), color=COLORS['filtered'], lw=2)
    ax.set_title('Butterworth Bandpass Filter - Frequency Response', fontsize=13, fontweight='bold')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.axvline(lowcut, color='grey', ls='--', lw=0.8, label=f'Low cut {lowcut} Hz')
    ax.axvline(highcut, color='grey', ls='--', lw=0.8, label=f'High cut {highcut} Hz')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'filter_frequency_response.png'))
    plt.close(fig)

    # -- Plot: raw vs filtered --
    idx = 0  # first occupied slot
    for t in range(n_slots):
        if signal_data[t, 0].var() > 0.5:
            idx = t
            break
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), dpi=150, sharex=True)
    axes[0].plot(signal_data[idx, 0], color=COLORS['raw'], lw=0.7)
    axes[0].set_title('Raw Signal (Channel 0)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Amplitude')
    axes[1].plot(filtered[idx, 0], color=COLORS['filtered'], lw=0.7)
    axes[1].set_title('After Butterworth Bandpass Filtering', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Sample Index')
    axes[1].set_ylabel('Amplitude')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'butterworth_filtering.png'))
    plt.close(fig)

    return filtered


#  SECTION 3 -- SIGNAL PROCESSING TECHNIQUE 2 : WAVELET DENOISING (DWT)
def apply_wavelet_denoising(signal_data, wavelet='db4', level=4):
    """
    Denoise signals using Discrete Wavelet Transform with VisuShrink
    (universal) soft thresholding.

    Returns
    -------
    denoised : ndarray, same shape as signal_data
    """
    n_slots, n_ch, n_samp = signal_data.shape
    denoised = np.zeros_like(signal_data)

    for t in range(n_slots):
        for ch in range(n_ch):
            coeffs = pywt.wavedec(signal_data[t, ch], wavelet, level=level)
            # Estimate noise sigma from finest detail coefficients (MAD)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            threshold = sigma * np.sqrt(2 * np.log(n_samp))
            # Soft-threshold detail coefficients (keep approximation)
            new_coeffs = [coeffs[0]]
            for c in coeffs[1:]:
                new_coeffs.append(pywt.threshold(c, threshold, mode='soft'))
            denoised[t, ch] = pywt.waverec(new_coeffs, wavelet)[:n_samp]

    # -- Plot: raw vs denoised --
    idx = 0
    for t in range(n_slots):
        if signal_data[t, 0].var() > 0.5:
            idx = t
            break
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), dpi=150, sharex=True)
    axes[0].plot(signal_data[idx, 0], color=COLORS['raw'], lw=0.7)
    axes[0].set_title('Raw Signal (Channel 0)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Amplitude')
    axes[1].plot(denoised[idx, 0], color=COLORS['denoised'], lw=0.7)
    axes[1].set_title('After Wavelet Denoising (db4, soft threshold)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Sample Index')
    axes[1].set_ylabel('Amplitude')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'wavelet_denoising.png'))
    plt.close(fig)

    # -- Plot: wavelet decomposition levels --
    coeffs = pywt.wavedec(signal_data[idx, 0], wavelet, level=level)
    fig, axes = plt.subplots(level + 1, 1, figsize=(10, 8), dpi=150)
    axes[0].plot(coeffs[0], color='#9C27B0', lw=0.8)
    axes[0].set_title('Approximation Coefficients (cA)', fontsize=10, fontweight='bold')
    for i in range(1, level + 1):
        axes[i].plot(coeffs[i], color='#E91E63', lw=0.6)
        axes[i].set_title(f'Detail Coefficients Level {i} (cD{i})', fontsize=10)
    fig.suptitle('Wavelet Decomposition Levels', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'wavelet_decomposition.png'))
    plt.close(fig)

    return denoised

#  SECTION 4 -- FEATURE EXTRACTION
def _extract_single(seg):
    """Extract 12 features from a single signal segment."""
    n = len(seg)
    eps = 1e-12

    # Energy / Statistical
    energy = np.mean(seg ** 2)
    var = np.var(seg)
    sk = skew(seg)
    ku = kurtosis(seg)
    peak = np.max(seg ** 2)
    papr = peak / (energy + eps)
    rms = np.sqrt(energy)

    # Time-Frequency
    fft_vals = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(n, d=1.0)
    psd = fft_vals ** 2
    psd_sum = psd.sum() + eps

    spectral_centroid = np.sum(freqs * psd) / psd_sum
    geo_mean = np.exp(np.mean(np.log(psd + eps)))
    arith_mean = np.mean(psd) + eps
    spectral_flatness = geo_mean / arith_mean
    bw_ratio = np.sum(psd > np.mean(psd)) / len(psd)
    zcr = np.sum(np.abs(np.diff(np.sign(seg))) > 0) / n
    autocorr = np.correlate(seg, seg, mode='full')
    mid = len(autocorr) // 2
    ac_lag1 = autocorr[mid + 1] / (autocorr[mid] + eps)
    max_psd = np.max(psd)

    return [energy, var, sk, ku, papr, rms,
            spectral_centroid, spectral_flatness, bw_ratio,
            zcr, ac_lag1, max_psd]


FEATURE_NAMES_BASE = ['energy', 'variance', 'skewness', 'kurtosis', 'papr',
                       'rms', 'spectral_centroid', 'spectral_flatness',
                       'bw_ratio', 'zcr', 'autocorr_lag1', 'max_psd']


def extract_features(raw_signals, filtered_signals, denoised_signals, labels):
    """
    Extract 24 features per sample (12 from filtered + 12 from denoised).

    Returns
    -------
    X : ndarray (n_samples, 24)
    y : ndarray (n_samples,)
    feature_names : list of str
    """
    n_slots, n_ch, _ = raw_signals.shape
    n_samples = n_slots * n_ch
    feat_names = ([f'filt_{f}' for f in FEATURE_NAMES_BASE] +
                  [f'dwt_{f}' for f in FEATURE_NAMES_BASE])
    X = np.zeros((n_samples, 24))
    y = np.zeros(n_samples, dtype=int)

    idx = 0
    for t in range(n_slots):
        for ch in range(n_ch):
            f1 = _extract_single(filtered_signals[t, ch])
            f2 = _extract_single(denoised_signals[t, ch])
            X[idx] = f1 + f2
            y[idx] = labels[t, ch]
            idx += 1

    # Replace NaN / Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"  > Feature matrix shape : {X.shape}")
    print(f"  > Feature names ({len(feat_names)}): {feat_names[:6]} ... {feat_names[-3:]}")
    return X, y, feat_names


#  SECTION 5 -- ML MODEL 1 : RANDOM FOREST CLASSIFIER
def train_random_forest(X_train, X_test, y_train, y_test, feat_names):
    """Train and evaluate a Random Forest classifier."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=200, max_depth=15,
                                random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y_train)

    y_pred = rf.predict(X_te)
    y_prob = rf.predict_proba(X_te)[:, 1]

    metrics = {
        'Accuracy':  accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'Recall':    recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'F1-Score':  f1_score(y_test, y_pred, average='weighted', zero_division=0),
    }
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    metrics['AUC'] = auc(fpr, tpr)

    print(f"  > Accuracy  = {metrics['Accuracy']:.4f}")
    print(f"  > Precision = {metrics['Precision']:.4f}")
    print(f"  > Recall    = {metrics['Recall']:.4f}")
    print(f"  > F1-Score  = {metrics['F1-Score']:.4f}")
    print(f"  > AUC       = {metrics['AUC']:.4f}")

    # -- Confusion matrix --
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Idle', 'Occupied'],
                yticklabels=['Idle', 'Occupied'], ax=ax)
    ax.set_title('Random Forest - Confusion Matrix', fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'confusion_matrix_rf.png'))
    plt.close(fig)

    # -- Feature importance --
    imp = rf.feature_importances_
    order = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.barh(range(len(order)), imp[order], color=COLORS['rf'], edgecolor='white')
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feat_names[i] for i in order])
    ax.invert_yaxis()
    ax.set_title('Random Forest - Top Feature Importances', fontsize=13, fontweight='bold')
    ax.set_xlabel('Importance')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'feature_importance_rf.png'))
    plt.close(fig)

    # save model
    joblib.dump(rf, os.path.join(OUT_DIR, 'rf_model.pkl'))

    return metrics, y_pred, y_prob, fpr, tpr

#  SECTION 6 -- ML MODEL 2 : LSTM NEURAL NETWORK
def create_sequences(X, y, seq_len=10):
    """Create overlapping sequences for LSTM input."""
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs), np.array(ys)


def train_lstm(X_full, y_full):
    """
    Train and evaluate an LSTM neural network.

    Uses a CHRONOLOGICAL (time-ordered) train/test split so that
    temporal patterns are preserved -- LSTMs need sequential data.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)

    seq_len = 10
    X_seq, y_seq = create_sequences(X_scaled, y_full, seq_len)

    # Chronological split: first 80% train, last 20% test
    split = int(len(X_seq) * 0.8)
    X_tr_seq, X_te_seq = X_seq[:split], X_seq[split:]
    y_tr_seq, y_te_seq = y_seq[:split], y_seq[split:]

    print(f"  > LSTM sequences -> Train: {len(X_tr_seq)}  Test: {len(X_te_seq)}")

    n_features = X_tr_seq.shape[2]

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, n_features)),
        Dropout(0.3),
        LSTM(32),
        Dropout(0.3),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=['accuracy'])

    early_stop = EarlyStopping(monitor='val_loss', patience=5,
                               restore_best_weights=True, verbose=0)

    history = model.fit(X_tr_seq, y_tr_seq, epochs=50, batch_size=64,
                        validation_split=0.2, callbacks=[early_stop],
                        verbose=0)

    # -- Training curves --
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    axes[0].plot(history.history['loss'], label='Train', color=COLORS['lstm'], lw=2)
    axes[0].plot(history.history['val_loss'], label='Val', color=COLORS['rf'], lw=2)
    axes[0].set_title('LSTM - Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[1].plot(history.history['accuracy'], label='Train', color=COLORS['lstm'], lw=2)
    axes[1].plot(history.history['val_accuracy'], label='Val', color=COLORS['rf'], lw=2)
    axes[1].set_title('LSTM - Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'lstm_training_history.png'))
    plt.close(fig)

    # -- Predict & evaluate --
    y_prob = model.predict(X_te_seq, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        'Accuracy':  accuracy_score(y_te_seq, y_pred),
        'Precision': precision_score(y_te_seq, y_pred, average='weighted', zero_division=0),
        'Recall':    recall_score(y_te_seq, y_pred, average='weighted', zero_division=0),
        'F1-Score':  f1_score(y_te_seq, y_pred, average='weighted', zero_division=0),
    }
    fpr, tpr, _ = roc_curve(y_te_seq, y_prob)
    metrics['AUC'] = auc(fpr, tpr)

    print(f"  > Accuracy  = {metrics['Accuracy']:.4f}")
    print(f"  > Precision = {metrics['Precision']:.4f}")
    print(f"  > Recall    = {metrics['Recall']:.4f}")
    print(f"  > F1-Score  = {metrics['F1-Score']:.4f}")
    print(f"  > AUC       = {metrics['AUC']:.4f}")

    # -- Confusion matrix --
    cm = confusion_matrix(y_te_seq, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['Idle', 'Occupied'],
                yticklabels=['Idle', 'Occupied'], ax=ax)
    ax.set_title('LSTM - Confusion Matrix', fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'confusion_matrix_lstm.png'))
    plt.close(fig)

    # save model
    model.save(os.path.join(OUT_DIR, 'lstm_model.keras'))

    return metrics, y_pred, y_prob, fpr, tpr, y_te_seq

#  SECTION 7 -- MODEL COMPARISON & VISUALIZATION
def compare_models(rf_metrics, lstm_metrics,
                   rf_fpr, rf_tpr, lstm_fpr, lstm_tpr):
    """Generate comparison plots and save results."""

    # -- Comparison table --
    df = pd.DataFrame({
        'Metric': list(rf_metrics.keys()),
        'Random Forest': [f"{v:.4f}" for v in rf_metrics.values()],
        'LSTM':          [f"{v:.4f}" for v in lstm_metrics.values()],
    })
    print("\n" + df.to_string(index=False))
    df.to_csv(os.path.join(OUT_DIR, 'model_comparison.csv'), index=False)

    # -- Grouped bar chart --
    metric_names = list(rf_metrics.keys())
    rf_vals  = list(rf_metrics.values())
    lstm_vals = list(lstm_metrics.values())
    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    bars1 = ax.bar(x - width/2, rf_vals,  width, label='Random Forest',
                   color=COLORS['rf'], edgecolor='white')
    bars2 = ax.bar(x + width/2, lstm_vals, width, label='LSTM',
                   color=COLORS['lstm'], edgecolor='white')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.15)
    ax.legend()
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'model_comparison_bar.png'))
    plt.close(fig)

    # -- ROC curves --
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.plot(rf_fpr, rf_tpr, color=COLORS['rf'], lw=2,
            label=f"Random Forest (AUC = {rf_metrics['AUC']:.3f})")
    ax.plot(lstm_fpr, lstm_tpr, color=COLORS['lstm'], lw=2,
            label=f"LSTM (AUC = {lstm_metrics['AUC']:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Baseline')
    ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'roc_curves.png'))
    plt.close(fig)

#  SECTION 8 -- MAIN 
def main():
    start = time.time()

    print("=" * 70)
    print("  ML-Based Spectrum Occupancy Prediction -- Pipeline")
    print("=" * 70)

    # -- 1. Data generation --
    print("\n[1/7] GENERATING SYNTHETIC SPECTRUM DATA")
    raw_signals, labels = generate_spectrum_data(
        n_time_slots=2000, n_channels=8, snr_db=5)

    # -- 2. Butterworth filter --
    print("\n[2/7] APPLYING BUTTERWORTH BANDPASS FILTER")
    filtered = apply_butterworth_filter(raw_signals)
    print("  [OK] Filtering complete -- plots saved")

    # -- 3. Wavelet denoising --
    print("\n[3/7] APPLYING WAVELET DENOISING (DWT)")
    denoised = apply_wavelet_denoising(raw_signals)
    print("  [OK] Denoising complete -- plots saved")

    # -- 4. Feature extraction --
    print("\n[4/7] EXTRACTING FEATURES")
    X, y, feat_names = extract_features(raw_signals, filtered, denoised, labels)

    # -- 5. Train/test split (for Random Forest) --
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    print(f"  > Train: {X_train.shape[0]}   Test: {X_test.shape[0]}")

    # -- 6. Random Forest --
    print("\n[5/7] TRAINING RANDOM FOREST")
    rf_metrics, rf_pred, rf_prob, rf_fpr, rf_tpr = train_random_forest(
        X_train, X_test, y_train, y_test, feat_names)

    # -- 7. LSTM (uses full data with chronological split) --
    print("\n[6/7] TRAINING LSTM NEURAL NETWORK")
    lstm_metrics, lstm_pred, lstm_prob, lstm_fpr, lstm_tpr, lstm_y_test = \
        train_lstm(X, y)

    # -- 8. Compare --
    print("\n[7/7] COMPARING MODELS")
    compare_models(rf_metrics, lstm_metrics,
                   rf_fpr, rf_tpr, lstm_fpr, lstm_tpr)

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print(f"  PIPELINE COMPLETE -- Total time: {elapsed:.1f}s")
    print(f"  All results saved to: {OUT_DIR}")
    print("=" * 70)

    # -- Summary table --
    print("\n" + "-" * 54)
    print("          FINAL RESULTS SUMMARY")
    print("-" * 54)
    print(f"{'Metric':<12s} {'Random Forest':>15s} {'LSTM':>15s}")
    print("-" * 54)
    for k in rf_metrics:
        print(f"{k:<12s} {rf_metrics[k]:>15.4f} {lstm_metrics[k]:>15.4f}")
    print("-" * 54)

    winner = 'Random Forest' if rf_metrics['F1-Score'] >= lstm_metrics['F1-Score'] else 'LSTM'
    print(f"\n  >> Best model (by F1): {winner}")


if __name__ == '__main__':
    main()
