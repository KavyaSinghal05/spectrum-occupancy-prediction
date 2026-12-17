# ML-Based Spectrum Occupancy Prediction for Cognitive Radio Networks

**Name:** Kavya Singhal  
**Roll No:** 2401020194  
**Subject:** Machine Learning for Signal Processing (MLSP) — PBL

---

## Project Overview

This project implements an **ML-based Spectrum Occupancy Prediction** system for 
Cognitive Radio Networks (CRN). The system predicts whether a licensed frequency 
channel is **Occupied** (by a Primary User) or **Idle** (available for 
Secondary Users) using signal processing and machine learning techniques.

## Dataset

**Name:** Synthetic Cognitive Radio Spectrum Occupancy Dataset  
**Source:** Generated programmatically (in-code) using standard CRN simulation models  
**Description:**
- 2-state Markov chain models Primary User ON/OFF traffic patterns
- BPSK-modulated signals for occupied channels
- Additive White Gaussian Noise (AWGN) at configurable SNR
- Rayleigh fading channel model
- 2,000 time slots × 8 frequency channels = 16,000 samples

## Signal Processing Techniques

| # | Technique | Library | Purpose |
|---|-----------|---------|---------|
| 1 | **Butterworth Bandpass Filter** | `scipy.signal` | Remove out-of-band noise and interference |
| 2 | **Wavelet Denoising (DWT)** | `PyWavelets` | Remove in-band noise via soft thresholding |

## ML Algorithms

| # | Algorithm | Library | Type |
|---|-----------|---------|------|
| 1 | **Random Forest Classifier** | `scikit-learn` | Ensemble (Classical ML) |
| 2 | **LSTM Neural Network** | `TensorFlow/Keras` | Deep Learning (Sequential) |

## Evaluation Metrics

- **Accuracy** — Overall correct predictions
- **Precision** — Ratio of correct positive predictions
- **Recall** — Ratio of detected actual positives
- **F1-Score** — Harmonic mean of precision and recall
- **ROC-AUC** — Area under the ROC curve

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python 2401020194_KavyaSinghal_MLSP_PBL.py
```

All results (plots, models, CSV) are saved to the `mlsp_results/` folder.

## Output Files

| File | Description |
|------|-------------|
| `butterworth_filtering.png` | Raw vs filtered signal comparison |
| `filter_frequency_response.png` | Butterworth filter frequency response |
| `wavelet_denoising.png` | Raw vs denoised signal comparison |
| `wavelet_decomposition.png` | DWT decomposition levels |
| `confusion_matrix_rf.png` | Random Forest confusion matrix |
| `confusion_matrix_lstm.png` | LSTM confusion matrix |
| `feature_importance_rf.png` | Top feature importances |
| `lstm_training_history.png` | LSTM training curves |
| `model_comparison_bar.png` | Side-by-side metric comparison |
| `roc_curves.png` | ROC curves for both models |
| `model_comparison.csv` | Tabulated metric results |
