#!/usr/bin/env python3
"""Export trained Edge-DSP weights, SOS filters, presets, benchmarks, and assets for the Web Studio."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from edge_dsp.features import FEATURE_NAMES, extract_feature_matrix, extract_features
from edge_dsp.filters import (
    compute_envelope,
    design_bandpass_butterworth,
    design_notch_filter,
    preprocess_signal,
)
from edge_dsp.model import (
    EdgeMLPClassifier,
    MahalanobisAnomalyDetector,
    StandardScaler,
)
from edge_dsp.simulator import (
    FAULT_CLASSES,
    BearingGeometry,
    generate_dataset,
    generate_signal,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_SRC_DIR = DOCS_DIR / "assets"
BENCHMARK_JSON = DOCS_DIR / "benchmark_results.json"
C_HEADER_PATH = REPO_ROOT / "c_export" / "edge_dsp_model.h"

WEB_DIR = REPO_ROOT / "web"
WEB_DATA_DIR = WEB_DIR / "data"
WEB_ASSETS_DIR = WEB_DIR / "assets"

FS = 12000.0
DURATION = 0.5


def _stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.25,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _round_list(arr: np.ndarray, decimals: int = 5) -> List[float]:
    return [round(float(v), decimals) for v in arr]


def _compute_single_sided_fft(
    sig: np.ndarray, fs: float, max_freq: float = 500.0
) -> Tuple[List[float], List[float]]:
    n = sig.shape[0]
    win = np.hanning(n)
    win_norm = float(np.sum(win))
    spec = np.fft.rfft((sig - np.mean(sig)) * win)
    mag = (2.0 / win_norm) * np.abs(spec)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = freqs <= max_freq
    return _round_list(freqs[mask], 2), _round_list(mag[mask], 5)


def _predict_single(
    feat: np.ndarray,
    scaler: StandardScaler,
    mlp: EdgeMLPClassifier,
    anomaly: MahalanobisAnomalyDetector,
    class_names: List[str],
) -> Dict[str, Any]:
    x_s = scaler.transform(feat[np.newaxis, :])[0]
    probs = mlp.predict_proba(x_s)
    cls_idx = int(np.argmax(probs))
    anom_score = float(anomaly.score(x_s))
    return {
        "class_idx": cls_idx,
        "class_name": class_names[cls_idx],
        "probs": _round_list(probs, 6),
        "anomaly_score": round(anom_score, 4),
        "is_anomaly": bool(anom_score > float(anomaly.threshold_)),
    }


def _build_preset(
    preset_key: str,
    raw_sig: np.ndarray,
    rpm: float,
    fs: float,
    bearing: BearingGeometry,
    scaler: StandardScaler,
    mlp: EdgeMLPClassifier,
    anomaly: MahalanobisAnomalyDetector,
    class_names: List[str],
) -> Dict[str, Any]:
    filtered_sig = preprocess_signal(raw_sig, fs=fs)

    # First 150 ms downsampled by 3 -> 600 points (4 kHz visual rate)
    n_150ms = int(round(0.150 * fs))
    step = 3
    idx_time = np.arange(0, min(n_150ms, len(raw_sig)), step)
    time_ms = _round_list((idx_time / fs) * 1000.0, 3)

    fft_freqs, fft_raw_mag = _compute_single_sided_fft(raw_sig, fs, max_freq=500.0)
    _, fft_filt_mag = _compute_single_sided_fft(filtered_sig, fs, max_freq=500.0)

    _, env_freqs_raw, env_mag_raw = compute_envelope(raw_sig, fs=fs, band=(1500.0, 4500.0))
    _, env_freqs_filt, env_mag_filt = compute_envelope(filtered_sig, fs=fs, band=(1500.0, 4500.0))
    env_mask = env_freqs_filt <= 400.0

    feat_filt = extract_features(raw_sig, fs=fs, rpm=rpm, bearing=bearing, apply_preprocessing=True)
    feat_raw = extract_features(raw_sig, fs=fs, rpm=rpm, bearing=bearing, apply_preprocessing=False)

    return {
        "key": preset_key,
        "rpm": rpm,
        "severity": 1.0 if preset_key != "unknown_ood_fault" else 2.0,
        "snr_db": 12.0,
        "mains_hum": True,
        "time_ms": time_ms,
        "wave_raw": _round_list(raw_sig[idx_time], 4),
        "wave_filtered": _round_list(filtered_sig[idx_time], 4),
        "fft_freqs": fft_freqs,
        "fft_raw": fft_raw_mag,
        "fft_filtered": fft_filt_mag,
        "env_freqs": _round_list(env_freqs_filt[env_mask], 2),
        "env_raw": _round_list(env_mag_raw[env_mask], 5),
        "env_filtered": _round_list(env_mag_filt[env_mask], 5),
        "features_raw": _round_list(feat_raw, 6),
        "features_filtered": _round_list(feat_filt, 6),
        "prediction_raw": _predict_single(feat_raw, scaler, mlp, anomaly, class_names),
        "prediction_filtered": _predict_single(feat_filt, scaler, mlp, anomaly, class_names),
    }


def main() -> None:
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    WEB_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    class_names = list(FAULT_CLASSES)
    bearing = BearingGeometry()

    print("[1/4] Training deterministic Edge-DSP pipeline (matching run_pipeline.py)...")
    train_val_signals, train_val_labels, train_val_meta = generate_dataset(
        samples_per_class=80,
        fs=FS,
        duration=DURATION,
        seed=42,
        rpm_range=(1400.0, 2100.0),
    )
    X_tv = extract_feature_matrix(train_val_signals, train_val_meta, fs=FS)
    X_train, y_train, X_val, y_val = _stratified_split(
        X_tv, train_val_labels, val_ratio=0.25, seed=123
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)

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

    healthy_idx = class_names.index("healthy")
    anomaly = MahalanobisAnomalyDetector(reg=1e-2).fit(
        X_train_s[y_train == healthy_idx],
        percentile=99.0,
    )

    print("[2/4] Designing exact SOS biquad filters & generating 6 verified presets at 1800 RPM...")
    sos_50 = design_notch_filter(f0=50.0, q=30.0, fs=FS)
    sos_100 = design_notch_filter(f0=100.0, q=30.0, fs=FS)
    sos_bp = design_bandpass_butterworth(lowcut=10.0, highcut=5000.0, fs=FS, order=4)
    sos_preprocess = np.vstack([sos_50, sos_100, sos_bp])
    sos_envelope_bp = design_bandpass_butterworth(lowcut=1500.0, highcut=4500.0, fs=FS, order=4)

    presets: Dict[str, Any] = {}
    preset_rpm = 1800.0
    preset_dur = 0.5  # 6000 samples (matches training duration)

    for idx, cls in enumerate(class_names):
        _, raw_sig, _ = generate_signal(
            fault_class=cls,
            rpm=preset_rpm,
            fs=FS,
            duration=preset_dur,
            severity=1.0,
            snr_db=12.0,
            seed=500 + idx,
            bearing=bearing,
            include_mains_and_drift=True,
        )
        presets[cls] = _build_preset(
            cls, raw_sig, preset_rpm, FS, bearing, scaler, mlp, anomaly, class_names
        )

    # 6th preset: Unknown Severe OOD Fault (combined severe bearing + unbalance + 3450 Hz rub)
    t_ood, sig_brg, _ = generate_signal(
        fault_class="bearing_outer_race",
        rpm=preset_rpm,
        fs=FS,
        duration=preset_dur,
        severity=2.1,
        snr_db=12.0,
        seed=9001,
        bearing=bearing,
        include_mains_and_drift=True,
    )
    _, sig_unb, _ = generate_signal(
        fault_class="unbalance",
        rpm=preset_rpm,
        fs=FS,
        duration=preset_dur,
        severity=1.9,
        snr_db=18.0,
        seed=9002,
        bearing=bearing,
        include_mains_and_drift=False,
    )
    fr_ood = preset_rpm / 60.0
    rub = 1.2 * np.sin(2.0 * np.pi * 3450.0 * t_ood) * (1.0 + 0.5 * np.sin(2.0 * np.pi * fr_ood * t_ood))
    raw_ood = sig_brg + sig_unb + rub
    presets["unknown_ood_fault"] = _build_preset(
        "unknown_ood_fault", raw_ood, preset_rpm, FS, bearing, scaler, mlp, anomaly, class_names
    )

    print("[3/4] Loading benchmarks & C99 header, writing web/data/model_bundle.json...")
    benchmarks = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    c99_header = C_HEADER_PATH.read_text(encoding="utf-8")

    bundle = {
        "sampling_rate_hz": FS,
        "bearing": {
            "name": "SKF 6205",
            "n_balls": bearing.n_balls,
            "ball_diameter_mm": bearing.ball_diameter_mm,
            "pitch_diameter_mm": bearing.pitch_diameter_mm,
            "contact_angle_deg": bearing.contact_angle_deg,
        },
        "feature_names": list(FEATURE_NAMES),
        "class_names": class_names,
        "scaler": {
            "mean": [float(v) for v in scaler.mean_],
            "std": [float(v) for v in scaler.std_],
        },
        "mlp": {
            "W1": [[float(v) for v in row] for row in mlp.W1],
            "b1": [float(v) for v in mlp.b1],
            "W2": [[float(v) for v in row] for row in mlp.W2],
            "b2": [float(v) for v in mlp.b2],
        },
        "anomaly": {
            "mean": [float(v) for v in anomaly.mean_],
            "inv_cov": [[float(v) for v in row] for row in anomaly.inv_cov_],
            "threshold": float(anomaly.threshold_),
        },
        "filters": {
            "sos_preprocess": [[float(v) for v in row] for row in sos_preprocess],
            "sos_envelope_bp": [[float(v) for v in row] for row in sos_envelope_bp],
        },
        "benchmarks": benchmarks,
        "c99_header": c99_header,
        "presets": presets,
    }

    bundle_path = WEB_DATA_DIR / "model_bundle.json"
    bundle_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = bundle_path.stat().st_size / 1024.0
    print(f"      Wrote {bundle_path} ({size_kb:.1f} KB)")

    print("[4/4] Copying diagnostic figures 01_*.png .. 05_*.png to web/assets/...")
    copied = 0
    for png in sorted(ASSETS_SRC_DIR.glob("0[1-5]_*.png")):
        shutil.copy2(png, WEB_ASSETS_DIR / png.name)
        copied += 1
    print(f"      Copied {copied} PNG assets to {WEB_ASSETS_DIR}")

    for k, p in presets.items():
        pf = p["prediction_filtered"]
        print(
            f"      Preset [{k:21s}] -> Pred: {pf['class_name']:21s} "
            f"(conf={max(pf['probs'])*100:5.1f}%, Mahalanobis={pf['anomaly_score']:6.2f}, OOD={pf['is_anomaly']})"
        )


if __name__ == "__main__":
    main()
