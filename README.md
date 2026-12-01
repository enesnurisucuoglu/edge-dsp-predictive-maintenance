# Edge-DSP Predictive Maintenance

[![Edge-DSP CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![C99 Embedded](https://img.shields.io/badge/C99-MCU%20Ready-A8B9CC?logo=c&logoColor=black)](c_export/)
[![Zero ML Frameworks](https://img.shields.io/badge/Inference-Pure%20NumPy%20%26%20C99-34D399)](#c99-mcu-deployment-guide)

An end-to-end **Digital Signal Processing (DSP) and Edge-AI predictive maintenance framework** for rotating industrial machinery. It simulates physics-based **SKF 6205** rolling-element bearing and shaft faults under realistic industrial noise, applies numerically stable **Second-Order Section (SOS) IIR filters** and **Hilbert Transform envelope demodulation**, trains a zero-dependency **Edge MLP fault classifier + Mahalanobis out-of-distribution (OOD) anomaly detector**, and exports the trained pipeline into a **static, `malloc`-free C99 header** verified for numerical parity with `gcc`.

---

## System Architecture

```mermaid
flowchart LR
    A["SKF 6205 Physics Simulator<br/>(5 Fault Classes + OOD Fault)<br/>fs = 12 kHz, 50/100 Hz Hum + Drift + AWGN"] --> B["SOS IIR Conditioning<br/>50/100 Hz Notch (Q=30)<br/>4th-Order Butterworth BP (5–4500 Hz)"]
    B --> C["Hilbert Envelope Demodulation<br/>1.8–4.0 kHz Resonance Band<br/>z(t) = x(t) + j·H{x(t)}"]
    B --> D["18-D Feature Vector<br/>Time (7) + Welch PSD (8) + Envelope (3)"]
    C --> D
    D --> E["StandardScaler + Edge MLP<br/>18 → 16 (ReLU) → 5 (Softmax)"]
    D --> F["Mahalanobis OOD Detector<br/>Standardized 18-D Feature Space"]
    E --> G["C99 Header Exporter<br/>Static Flash/RAM, Zero malloc"]
    F --> G
    G --> H["GCC Parity Harness<br/>Python vs. C99 Verification"]
```

---

## Physics & DSP Foundations

### 1. SKF 6205 Rolling-Element Bearing Kinematics
The simulator models an **SKF 6205** deep-groove ball bearing ($N_b = 9$ rolling elements, ball diameter $d = 7.94\text{ mm}$, pitch diameter $D = 39.04\text{ mm}$, contact angle $\phi = 0^\circ$) coupled to a variable-speed induction motor shaft rotating at $f_r = \text{RPM} / 60\text{ Hz}$:

$$\text{FTF} = \frac{f_r}{2}\left(1 - \frac{d}{D}\cos\phi\right)$$

$$\text{BPFO} = \frac{N_b f_r}{2}\left(1 - \frac{d}{D}\cos\phi\right) \approx 3.585\,f_r$$

$$\text{BPFI} = \frac{N_b f_r}{2}\left(1 + \frac{d}{D}\cos\phi\right) \approx 5.415\,f_r$$

$$\text{BSF} = \frac{D}{2d}f_r\left(1 - \left(\frac{d}{D}\cos\phi\right)^2\right) \approx 2.357\,f_r$$

At $1800\text{ RPM}$ ($f_r = 30.0\text{ Hz}$), an outer-race spall generates periodic structural impacts at $\text{BPFO} \approx 107.54\text{ Hz}$ exciting a high-frequency housing resonance near $2.8\text{ kHz}$.

### 2. Second-Order Sections (SOS) IIR Filtering
All IIR filters (50/100 Hz mains notch + 4th-order Butterworth band-pass) are realized as cascaded biquad sections for guaranteed BIBO stability ($\max |p_k| < 1$) and direct mapping to ARM CMSIS-DSP `arm_biquad_cascade_df2T_f32`:

$$H(z) = \prod_{k=1}^{M} \frac{b_{0k} + b_{1k} z^{-1} + b_{2k} z^{-2}}{1 + a_{1k} z^{-1} + a_{2k} z^{-2}}$$

### 3. Hilbert Envelope Demodulation
Early bearing spalls carry minimal energy at BPFO in the raw FFT and are easily masked by shaft harmonics and mains hum. Band-passing the structural resonance ($1.8\text{–}4.0\text{ kHz}$) and computing the analytic signal recovers the modulating impact rate:

$$z(t) = x_{\text{bp}}(t) + j\,\mathcal{H}\{x_{\text{bp}}(t)\}, \qquad e(t) = |z(t)| - \overline{|z(t)|}$$

### 4. Unsupervised Out-of-Distribution (OOD) Anomaly Detection
To catch catastrophic or novel fault modes absent from the training classes (e.g., severe combined bearing spall + heavy unbalance + high-frequency rub), a regularized Mahalanobis detector monitors the standardized 18-D feature vector $\tilde{\mathbf{x}} \in \mathbb{R}^{18}$ against the healthy operating baseline $(\boldsymbol{\mu}_0, \boldsymbol{\Sigma}_0)$:

$$d(\tilde{\mathbf{x}}) = \sqrt{(\tilde{\mathbf{x}} - \boldsymbol{\mu}_0)^\top (\boldsymbol{\Sigma}_0 + \lambda \mathbf{I})^{-1} (\tilde{\mathbf{x}} - \boldsymbol{\mu}_0)}$$

---

## Diagnostic Visualizations

### 1. Multi-Class Vibration Signatures (Time & FFT)
![Time Domain and FFT Signatures](docs/assets/01_signals_and_fft.png)

### 2. SOS IIR Filter Bode Response & Z-Plane BIBO Stability
![Filter Bode and Pole-Zero Plot](docs/assets/02_filter_bode_polezero.png)

### 3. Hilbert Envelope Demodulation (BPFO Harmonic Extraction)
![Hilbert Envelope Demodulation](docs/assets/03_envelope_demodulation.png)

### 4. STFT Time-Frequency Spectrogram Comparison
![STFT Spectrogram Comparison](docs/assets/04_stft_spectrogram.png)

### 5. Classifier Confusion Matrix & Mahalanobis OOD Separation
![Confusion Matrix and Anomaly Detection](docs/assets/05_confusion_and_anomaly.png)

---

## Benchmark Results

> Measured automatically by `scripts/run_pipeline.py` and persisted to [`docs/benchmark_results.json`](docs/benchmark_results.json).

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **50 Hz Notch Attenuation** | **64.78 dB** | SOS IIR notch ($Q = 30$), zero-phase |
| **Feature Vector Dimension** | **18** | Time (7) + Welch PSD (8) + Hilbert Envelope (3) |
| **Test Set Accuracy (5-Class)** | **100.00%** | 100/100 on unseen RPMs (1450–2250 RPM) & seeds |
| **Macro F1 Score** | **1.0000** | Balanced across all 5 fault classes |
| **OOD Anomaly AUROC** | **1.0000** | Unseen severe combined spall + unbalance + rub fault |
| **OOD Anomaly F1 @ Threshold** | **0.9804** | 99th-percentile Mahalanobis gate ($\tau = 4.15$) |
| **Python vs. C99 Max Prob Diff** | **1.74e-07** | 100/100 class match (`gcc -std=c99 -O2 -Wall -Wextra -Werror`) |
| **Python vs. C99 Max Anomaly Diff** | **8.96e-06** | Float32 C99 vs. Float64 Python parity |
| **C99 Flash Footprint (Weights)** | **3,072 B** | `const float` weights, scaler & precision matrix (3.0 KB) |
| **C99 Peak RAM (Activations)** | **248 B** | Stack-allocated, zero `malloc` |

---

## C99 MCU Deployment Guide

Running the pipeline exports a self-contained C99 header (`c_export/edge_dsp_model.h`) with **zero dynamic memory allocation**, `const` weight tables placed in Flash (`.rodata`), and a single-function inference entry point suitable for STM32 (Cortex-M4F/M7), ESP32, or nRF52 targets:

```c
#include "edge_dsp_model.h"

void run_diagnostics_tick(const float features[EDGE_DSP_NUM_FEATURES]) {
    float probs[EDGE_DSP_NUM_CLASSES];
    float anomaly_score = 0.0f;

    int pred_class = edge_dsp_predict(features, probs, &anomaly_score);

    if (anomaly_score > EDGE_DSP_ANOMALY_THRESHOLD) {
        // Trigger high-priority unknown-fault maintenance alert
    } else {
        // Report classified fault state (pred_class) and confidence (probs[pred_class])
    }
}
```

### Compiling the C99 Parity Harness Locally
```bash
gcc -std=c99 -O2 -Wall -Wextra -Werror c_export/verify_parity.c -I c_export -lm -o c_export/verify_parity
```

---

## Repository Structure

```text
edge-dsp-predictive-maintenance/
├── src/edge_dsp/
│   ├── simulator.py       # SKF 6205 bearing kinematics & 5-class + OOD signal generator
│   ├── filters.py         # SOS IIR notch/Butterworth, FIR bandpass, Hilbert envelope
│   ├── features.py        # 18-D time, Welch PSD, and envelope feature extractor
│   ├── model.py           # Pure-NumPy StandardScaler, EdgeMLP, Mahalanobis OOD detector
│   ├── c_exporter.py      # Static C99 header generator & GCC parity verifier
│   └── visualize.py       # Dark-theme 180 DPI publication-grade diagnostic plots
├── scripts/
│   └── run_pipeline.py    # End-to-end training, C99 export, parity check & plot generation
├── tests/                 # Unit tests for DSP, kinematics, ML, and C99 parity
├── c_export/              # Generated C99 header & parity harness
├── docs/
│   ├── assets/            # Generated PNG figures (01–05)
│   └── benchmark_results.json
└── .github/workflows/ci.yml
```

---

## Quick Start

```bash
# 1. Install dependencies (NumPy, SciPy, Matplotlib)
pip install -r requirements.txt

# 2. Run the full unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 3. Run the end-to-end DSP + Edge-AI + C99 parity + visualization pipeline
MPLCONFIGDIR=/tmp/matplotlib PYTHONPATH=src python3 scripts/run_pipeline.py
```
