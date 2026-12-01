#!/usr/bin/env python3
"""End-to-end Edge-DSP Predictive Maintenance pipeline.

Executes:
1. SKF 6205 bearing & rotating machinery dataset generation (unseen test seeds/RPMs)
2. SOS IIR filter design, notch attenuation measurement, and Bode/Z-plane analysis
3. 18-D time, Welch PSD, and Hilbert envelope feature extraction
4. StandardScaler + EdgeMLPClassifier training and test evaluation
5. Mahalanobis OOD anomaly detector calibration and evaluation on unseen severe faults
6. Static C99 microcontroller header export and GCC numerical parity verification
7. Generation of all 5 dark-theme diagnostic figures in ``docs/assets/``
8. Export of all measured metrics to ``docs/benchmark_results.json``
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Ensure matplotlib has a writable config directory in headless/sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from edge_dsp.c_exporter import export_to_c99, verify_c99_parity
from edge_dsp.features import FEATURE_NAMES, extract_feature_matrix, extract_features
from edge_dsp.filters import (
    compute_bode_and_pz,
    compute_envelope,
    design_bandpass_butterworth,
    design_notch_filter,
    measure_notch_attenuation_db,
    preprocess_signal,
)
from edge_dsp.model import (
    EdgeMLPClassifier,
    MahalanobisAnomalyDetector,
    StandardScaler,
    compute_accuracy,
    compute_auroc,
    compute_confusion_matrix,
    compute_f1,
)
from edge_dsp.simulator import (
    FAULT_CLASSES,
    BearingGeometry,
    generate_dataset,
    generate_signal,
)
from edge_dsp.visualize import (
    plot_confusion_and_anomaly,
    plot_envelope_demodulation,
    plot_filter_bode_and_pz,
    plot_signals_and_fft,
    plot_stft_comparison,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
BENCHMARK_JSON = REPO_ROOT / "docs" / "benchmark_results.json"
C_EXPORT_DIR = REPO_ROOT / "c_export"

FS = 12000.0
DURATION = 0.5


def _stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.25,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform a deterministic stratified train/val split."""
    rng = np.random.default_rng(seed)
    tr_idx: List[int] = []
    val_idx: List[int] = []
    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_val = max(1, int(round(len(cls_indices) * val_ratio)))
        val_idx.extend(cls_indices[:n_val].tolist())
        tr_idx.extend(cls_indices[n_val:].tolist())
    rng.shuffle(tr_idx)
    rng.shuffle(val_idx)
    return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]


def _generate_ood_severe_faults(
    n_samples: int = 50,
    fs: float = FS,
    duration: float = DURATION,
    seed: int = 9999,
) -> Tuple[List[np.ndarray], List[Dict[str, object]]]:
    """Synthesize unseen severe combined-fault signals for OOD anomaly evaluation.

    Combines severe outer-race bearing spalling, strong shaft unbalance, and
    high-frequency rub/impact transients outside the training distribution.
    """
    rng = np.random.default_rng(seed)
    bearing = BearingGeometry()
    signals: List[np.ndarray] = []
    metadata: List[Dict[str, object]] = []

    for _ in range(n_samples):
        rpm = float(rng.uniform(1450.0, 2250.0))
        s1 = int(rng.integers(0, 2**31 - 1))
        s2 = int(rng.integers(0, 2**31 - 1))
        t, sig_bearing, meta = generate_signal(
            fault_class="bearing_outer_race",
            rpm=rpm,
            fs=fs,
            duration=duration,
            severity=float(rng.uniform(1.8, 2.6)),
            snr_db=float(rng.uniform(10.0, 15.0)),
            seed=s1,
            bearing=bearing,
            include_mains_and_drift=True,
        )
        _, sig_unbal, _ = generate_signal(
            fault_class="unbalance",
            rpm=rpm,
            fs=fs,
            duration=duration,
            severity=float(rng.uniform(1.6, 2.4)),
            snr_db=18.0,
            seed=s2,
            bearing=bearing,
            include_mains_and_drift=False,
        )
        # Add unseen high-frequency rub carrier modulated by shaft rotation
        fr = rpm / 60.0
        rub = 1.2 * np.sin(2.0 * np.pi * 3450.0 * t) * (1.0 + 0.5 * np.sin(2.0 * np.pi * fr * t))
        combined = sig_bearing + sig_unbal + rub
        signals.append(combined)
        metadata.append(meta)

    return signals, metadata


def _per_class_metrics(cm: np.ndarray, class_names: List[str]) -> Tuple[Dict[str, Dict[str, float]], float]:
    """Compute per-class precision/recall/F1 and macro F1 from a confusion matrix."""
    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    for c, name in enumerate(class_names):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        f1s.append(f1)
    return per_class, float(np.mean(f1s))


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    C_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    class_names = list(FAULT_CLASSES)
    bearing = BearingGeometry()

    print("[1/6] Designing SOS IIR filters & measuring notch attenuation...")
    sos_notch = design_notch_filter(f0=50.0, q=30.0, fs=FS)
    sos_bp = design_bandpass_butterworth(lowcut=5.0, highcut=4500.0, fs=FS, order=4)
    notch_attenuation_db = float(measure_notch_attenuation_db(sos_notch, f0=50.0, fs=FS))
    bode_notch = compute_bode_and_pz(sos_notch, fs=FS)
    bode_bp = compute_bode_and_pz(sos_bp, fs=FS)
    print(f"      50 Hz Notch Attenuation: {notch_attenuation_db:.2f} dB")

    print("[2/6] Generating train/val & unseen test datasets (100 samples/class)...")
    train_val_signals, train_val_labels, train_val_meta = generate_dataset(
        samples_per_class=80,
        fs=FS,
        duration=DURATION,
        seed=42,
        rpm_range=(1400.0, 2100.0),
    )
    test_signals, test_labels, test_meta = generate_dataset(
        samples_per_class=20,
        fs=FS,
        duration=DURATION,
        seed=2026,
        rpm_range=(1450.0, 2250.0),
    )

    print("[3/6] Extracting 18-D time, frequency & Hilbert envelope features...")
    X_tv = extract_feature_matrix(train_val_signals, train_val_meta, fs=FS)
    X_test = extract_feature_matrix(test_signals, test_meta, fs=FS)

    X_train, y_train, X_val, y_val = _stratified_split(X_tv, train_val_labels, val_ratio=0.25, seed=123)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    print("[4/6] Training EdgeMLPClassifier & MahalanobisAnomalyDetector...")
    mlp = EdgeMLPClassifier(
        input_dim=len(FEATURE_NAMES),
        hidden_dim=16,
        num_classes=len(class_names),
        lr=0.01,
        l2=1e-3,
        epochs=400,
        seed=42,
    )
    mlp.fit(X_train_s, y_train, X_val=X_val_s, y_val=y_val)

    y_pred = mlp.predict(X_test_s)
    test_acc = float(compute_accuracy(test_labels, y_pred))
    cm = compute_confusion_matrix(test_labels, y_pred, num_classes=len(class_names))
    per_class, macro_f1 = _per_class_metrics(cm, class_names)

    # Fit Mahalanobis detector on healthy normal operating regime (class 0)
    healthy_idx = class_names.index("healthy")
    anomaly_detector = MahalanobisAnomalyDetector(reg=1e-2).fit(
        X_train_s[y_train == healthy_idx],
        percentile=99.0,
    )
    ood_signals, ood_meta = _generate_ood_severe_faults(n_samples=50, fs=FS, duration=DURATION, seed=9999)
    X_ood = extract_feature_matrix(ood_signals, ood_meta, fs=FS)
    X_ood_s = scaler.transform(X_ood)

    normal_scores = anomaly_detector.score(X_test_s[test_labels == healthy_idx])
    anomaly_scores = anomaly_detector.score(X_ood_s)

    y_anom_true = np.concatenate([np.zeros(len(normal_scores), dtype=np.int64), np.ones(len(anomaly_scores), dtype=np.int64)])
    all_anom_scores = np.concatenate([normal_scores, anomaly_scores])
    y_anom_pred = (all_anom_scores > anomaly_detector.threshold_).astype(np.int64)

    anomaly_auroc = float(compute_auroc(y_anom_true, all_anom_scores))
    anomaly_f1 = float(compute_f1(y_anom_true, y_anom_pred))

    print(f"      Test Accuracy: {test_acc * 100.0:.2f}% | Macro F1: {macro_f1:.4f}")
    print(f"      OOD Anomaly AUROC: {anomaly_auroc:.4f} | F1: {anomaly_f1:.4f} (thr={anomaly_detector.threshold_:.2f})")

    print("[5/6] Exporting static C99 header & running GCC numerical parity check...")
    export_info = export_to_c99(
        scaler=scaler,
        mlp=mlp,
        anomaly_detector=anomaly_detector,
        feature_names=list(FEATURE_NAMES),
        class_names=class_names,
        output_dir=C_EXPORT_DIR,
    )
    parity_info = verify_c99_parity(
        X_test=X_test,
        scaler=scaler,
        mlp=mlp,
        anomaly_detector=anomaly_detector,
        output_dir=C_EXPORT_DIR,
    )
    print(
        f"      C99 Flash: {export_info['flash_bytes']} B | RAM: {export_info['ram_bytes']} B | "
        f"Compiled: {parity_info['compiled']} | All Match: {parity_info['all_classes_match']} | "
        f"Max Prob Diff: {parity_info['max_prob_diff']:.2e}"
    )

    print("[6/6] Rendering 5 dark-theme diagnostic figures to docs/assets/...")
    demo_rpm = 1800.0
    demo_signals: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for i, cls in enumerate(class_names):
        t_demo, sig_demo, _ = generate_signal(
            fault_class=cls,
            rpm=demo_rpm,
            fs=FS,
            duration=1.0,
            severity=1.1,
            snr_db=12.0,
            seed=100 + i,
            bearing=bearing,
            include_mains_and_drift=True,
        )
        demo_signals[cls] = (t_demo, preprocess_signal(sig_demo, fs=FS))

    plot_signals_and_fft(demo_signals, fs=FS, out_path=ASSETS_DIR / "01_signals_and_fft.png")
    plot_filter_bode_and_pz(bode_notch, bode_bp, out_path=ASSETS_DIR / "02_filter_bode_polezero.png")

    t_brg, raw_brg, meta_brg = generate_signal(
        fault_class="bearing_outer_race",
        rpm=demo_rpm,
        fs=FS,
        duration=1.0,
        severity=1.2,
        snr_db=12.0,
        seed=777,
        bearing=bearing,
        include_mains_and_drift=True,
    )
    _, env_freqs, env_mag = compute_envelope(preprocess_signal(raw_brg, fs=FS), fs=FS)
    bpfo_hz = float(bearing.fault_frequencies(demo_rpm)["bpfo"])
    plot_envelope_demodulation(
        t=t_brg,
        raw_sig=raw_brg,
        env_freqs=env_freqs,
        env_mag=env_mag,
        bpfo_hz=bpfo_hz,
        out_path=ASSETS_DIR / "03_envelope_demodulation.png",
    )

    plot_stft_comparison(
        healthy_sig=demo_signals["healthy"][1],
        fault_sig=demo_signals["bearing_outer_race"][1],
        fs=FS,
        out_path=ASSETS_DIR / "04_stft_spectrogram.png",
    )

    plot_confusion_and_anomaly(
        cm=cm,
        class_names=class_names,
        normal_scores=normal_scores,
        anomaly_scores=anomaly_scores,
        threshold=float(anomaly_detector.threshold_),
        out_path=ASSETS_DIR / "05_confusion_and_anomaly.png",
    )

    # Persist structured benchmark results
    results = {
        "sampling_rate_hz": FS,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "class_names": class_names,
        "notch_attenuation_db": round(notch_attenuation_db, 4),
        "test_accuracy": round(test_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
        "anomaly_detection": {
            "auroc": round(anomaly_auroc, 6),
            "f1": round(anomaly_f1, 6),
            "threshold": round(float(anomaly_detector.threshold_), 6),
            "normal_mean_score": round(float(np.mean(normal_scores)), 4),
            "anomaly_mean_score": round(float(np.mean(anomaly_scores)), 4),
        },
        "c99_export": {
            "flash_bytes": int(export_info["flash_bytes"]),
            "ram_bytes": int(export_info["ram_bytes"]),
            "compiled": bool(parity_info["compiled"]),
            "all_classes_match": bool(parity_info["all_classes_match"]),
            "max_prob_diff": float(parity_info["max_prob_diff"]),
            "max_anomaly_diff": float(parity_info["max_anomaly_diff"]),
            "num_samples_verified": int(parity_info["num_samples"]),
        },
    }
    BENCHMARK_JSON.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Benchmark metrics written to {BENCHMARK_JSON}")


if __name__ == "__main__":
    main()
