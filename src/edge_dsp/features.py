"""Time-domain, frequency-domain, and Hilbert envelope feature extraction.

Defines a fixed, ordered ``FEATURE_NAMES`` schema shared identically between
the Python inference pipeline and the exported C99 microcontroller header.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import signal as sp_signal

from .filters import compute_envelope, preprocess_signal
from .simulator import BearingGeometry, SKF_6205


FEATURE_NAMES: List[str] = [
    # Time-domain (7)
    "rms",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "impulse_factor",
    # Frequency-domain (8)
    "spectral_centroid",
    "spectral_entropy",
    "spectral_bandwidth",
    "energy_1x_ratio",
    "energy_2x_ratio",
    "energy_3x_ratio",
    "subharmonic_energy_ratio",
    "hf_resonance_energy_ratio",
    # Hilbert envelope-spectrum domain (3)
    "env_bpfo_peak_ratio",
    "env_bpfo_energy_ratio",
    "env_bpfi_peak_ratio",
]


def _band_power(
    freqs: np.ndarray, psd: np.ndarray, center_hz: float, half_bw_hz: float
) -> float:
    mask = (freqs >= (center_hz - half_bw_hz)) & (freqs <= (center_hz + half_bw_hz))
    if not np.any(mask):
        return 0.0
    return float(np.sum(psd[mask]))


def extract_features(
    signal: np.ndarray,
    fs: float = 12000.0,
    rpm: float = 1800.0,
    bearing: BearingGeometry = SKF_6205,
    apply_preprocessing: bool = True,
) -> np.ndarray:
    """Extract 18 physics-informed time, frequency, and envelope features.

    Parameters
    ----------
    signal:
        1-D accelerometer waveform in g.
    fs:
        Sampling frequency in Hz (default 12000 Hz).
    rpm:
        Shaft rotational speed in RPM (default 1800 RPM).
    bearing:
        Bearing geometry for theoretical BPFO/BPFI tracking.
    apply_preprocessing:
        If True, runs the 50/100 Hz notch + 10-5000 Hz bandpass chain first.

    Returns
    -------
    np.ndarray
        1-D ``float64`` feature vector of shape ``(len(FEATURE_NAMES),)``.
    """
    x = np.asarray(signal, dtype=np.float64)
    if apply_preprocessing:
        x_clean = preprocess_signal(x, fs=fs)
    else:
        x_clean = x - np.mean(x)

    eps = 1e-12

    # --- 1. Time-domain features ---
    mu = float(np.mean(x_clean))
    centered = x_clean - mu
    rms = float(np.sqrt(np.mean(x_clean**2)))
    abs_x = np.abs(x_clean)
    peak = float(np.max(abs_x))
    peak_to_peak = float(np.max(x_clean) - np.min(x_clean))
    crest_factor = peak / (rms + eps)
    mean_abs = float(np.mean(abs_x))
    impulse_factor = peak / (mean_abs + eps)

    std = float(np.sqrt(np.mean(centered**2)))
    if std > eps:
        normed = centered / std
        kurtosis = float(np.mean(normed**4) - 3.0)
        skewness = float(np.mean(normed**3))
    else:
        kurtosis = 0.0
        skewness = 0.0

    # --- 2. Frequency-domain features (Welch PSD) ---
    nperseg = min(len(x_clean), 4096)
    freqs, psd = sp_signal.welch(x_clean, fs=fs, window="hann", nperseg=nperseg)
    psd = np.maximum(psd, 0.0)
    total_power = float(np.sum(psd)) + eps
    p_norm = psd / total_power

    spectral_centroid = float(np.sum(freqs * p_norm))
    spectral_bandwidth = float(
        np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * p_norm))
    )
    p_nz = p_norm[p_norm > 0.0]
    spectral_entropy = float(-np.sum(p_nz * np.log2(p_nz)) / np.log2(len(psd)))

    kin = bearing.fault_frequencies(rpm)
    fr = kin["shaft"]
    bw = max(3.0, 0.08 * fr)

    e1x = _band_power(freqs, psd, 1.0 * fr, bw) / total_power
    e2x = _band_power(freqs, psd, 2.0 * fr, bw) / total_power
    e3x = _band_power(freqs, psd, 3.0 * fr, bw) / total_power
    e_sub = (
        _band_power(freqs, psd, 0.5 * fr, bw)
        + _band_power(freqs, psd, 1.5 * fr, bw)
        + _band_power(freqs, psd, 2.5 * fr, bw)
    ) / total_power

    hf_mask = (freqs >= 1500.0) & (freqs <= 4500.0)
    hf_res_ratio = float(np.sum(psd[hf_mask])) / total_power

    # --- 3. Hilbert envelope-spectrum features ---
    _, env_freqs, env_mag = compute_envelope(x_clean, fs=fs, band=(1500.0, 4500.0))
    env_band_mask = (env_freqs >= 10.0) & (env_freqs <= 500.0)
    env_floor = float(np.median(env_mag[env_band_mask])) + eps
    env_psd = env_mag**2
    env_total_power = float(np.sum(env_psd[env_band_mask])) + eps

    bpfo = kin["bpfo"]
    bpfi = kin["bpfi"]
    env_bw = max(3.0, 0.04 * bpfo)

    bpfo_mask = (env_freqs >= bpfo - env_bw) & (env_freqs <= bpfo + env_bw)
    bpfo_2x_mask = (env_freqs >= 2.0 * bpfo - env_bw) & (
        env_freqs <= 2.0 * bpfo + env_bw
    )
    bpfi_mask = (env_freqs >= bpfi - env_bw) & (env_freqs <= bpfi + env_bw)

    env_bpfo_peak_ratio = (
        float(np.max(env_mag[bpfo_mask])) / env_floor if np.any(bpfo_mask) else 0.0
    )
    env_bpfo_energy_ratio = (
        float(np.sum(env_psd[bpfo_mask]) + np.sum(env_psd[bpfo_2x_mask]))
        / env_total_power
    )
    env_bpfi_peak_ratio = (
        float(np.max(env_mag[bpfi_mask])) / env_floor if np.any(bpfi_mask) else 0.0
    )

    return np.array(
        [
            rms,
            peak,
            peak_to_peak,
            crest_factor,
            kurtosis,
            skewness,
            impulse_factor,
            spectral_centroid,
            spectral_entropy,
            spectral_bandwidth,
            e1x,
            e2x,
            e3x,
            e_sub,
            hf_res_ratio,
            env_bpfo_peak_ratio,
            env_bpfo_energy_ratio,
            env_bpfi_peak_ratio,
        ],
        dtype=np.float64,
    )


def extract_feature_matrix(
    signals: List[np.ndarray],
    metadata: List[Dict[str, object]],
    fs: float = 12000.0,
) -> np.ndarray:
    """Extract an ``(N, D)`` float64 feature matrix from a list of signals and metadata."""
    if len(signals) != len(metadata):
        raise ValueError(
            f"Length mismatch: {len(signals)} signals vs {len(metadata)} metadata items."
        )
    rows = [
        extract_features(
            sig,
            fs=float(meta.get("fs", fs)),
            rpm=float(meta["rpm"]),
        )
        for sig, meta in zip(signals, metadata)
    ]
    return np.vstack(rows).astype(np.float64)
