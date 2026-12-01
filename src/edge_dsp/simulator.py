"""Physics-based rotating machinery and rolling-element bearing vibration simulator.

Models an SKF 6205 deep-groove ball bearing and coupled induction motor shaft
under five known operating/fault states, contaminated with realistic industrial
electromagnetic (50/100 Hz mains), baseline drift, and broadband AWGN noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


FAULT_CLASSES: Tuple[str, ...] = (
    "healthy",
    "unbalance",
    "misalignment",
    "bearing_outer_race",
    "mechanical_looseness",
)


@dataclass(frozen=True)
class BearingGeometry:
    """Rolling-element bearing kinematic geometry (defaults to SKF 6205)."""

    n_balls: int = 9
    ball_diameter_mm: float = 7.94
    pitch_diameter_mm: float = 39.04
    contact_angle_deg: float = 0.0

    def fault_frequencies(self, rpm: float) -> Dict[str, float]:
        """Compute exact kinematic characteristic fault frequencies in Hz.

        Parameters
        ----------
        rpm:
            Shaft rotational speed in revolutions per minute.

        Returns
        -------
        dict[str, float]
            Dictionary with keys ``"shaft"``, ``"bpfo"``, ``"bpfi"``,
            ``"bsf"``, and ``"ftf"``.
        """
        if rpm <= 0.0:
            raise ValueError(f"RPM must be positive, got {rpm}")

        fr = float(rpm) / 60.0
        cos_phi = float(np.cos(np.deg2rad(self.contact_angle_deg)))
        ratio = (self.ball_diameter_mm / self.pitch_diameter_mm) * cos_phi

        ftf = 0.5 * fr * (1.0 - ratio)
        bpfo = 0.5 * self.n_balls * fr * (1.0 - ratio)
        bpfi = 0.5 * self.n_balls * fr * (1.0 + ratio)
        bsf = (self.pitch_diameter_mm / (2.0 * self.ball_diameter_mm)) * fr * (
            1.0 - ratio**2
        )

        return {
            "shaft": fr,
            "bpfo": bpfo,
            "bpfi": bpfi,
            "bsf": bsf,
            "ftf": ftf,
        }


# Standard SKF 6205 deep-groove ball bearing
SKF_6205 = BearingGeometry()


def _damped_impulse_train(
    n_samples: int,
    fs: float,
    impact_freq_hz: float,
    resonance_hz: float,
    decay_tau_s: float,
    amplitude: float,
    rng: np.random.Generator,
    slip_jitter_frac: float = 0.004,
) -> np.ndarray:
    """Synthesize periodic bearing impacts exciting a structural resonance."""
    period_samples = fs / impact_freq_hz
    num_impacts = int(np.ceil(n_samples / period_samples)) + 1
    impulse_train = np.zeros(n_samples, dtype=np.float64)

    base_phase = rng.uniform(0.0, period_samples)
    for k in range(num_impacts):
        jitter = (
            rng.normal(0.0, slip_jitter_frac * period_samples)
            if slip_jitter_frac > 0.0
            else 0.0
        )
        idx = int(round(base_phase + k * period_samples + jitter))
        if 0 <= idx < n_samples:
            amp_var = amplitude * rng.uniform(0.92, 1.08)
            impulse_train[idx] += amp_var

    kernel_len = min(n_samples, max(64, int(round(6.0 * decay_tau_s * fs))))
    t_k = np.arange(kernel_len, dtype=np.float64) / fs
    kernel = np.exp(-t_k / decay_tau_s) * np.sin(2.0 * np.pi * resonance_hz * t_k)

    return np.convolve(impulse_train, kernel, mode="full")[:n_samples]


def generate_signal(
    fault_class: str,
    rpm: float = 1800.0,
    fs: float = 12000.0,
    duration: float = 1.0,
    severity: float = 1.0,
    snr_db: float = 12.0,
    seed: Optional[int] = None,
    bearing: BearingGeometry = SKF_6205,
    include_mains_and_drift: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Generate a synthetic rotating machinery accelerometer signal (in g).

    Parameters
    ----------
    fault_class:
        One of ``FAULT_CLASSES`` (``healthy``, ``unbalance``, ``misalignment``,
        ``bearing_outer_race``, ``mechanical_looseness``).
    rpm:
        Shaft speed in RPM.
    fs:
        Sampling frequency in Hz (default 12000 Hz).
    duration:
        Duration in seconds (default 1.0 s).
    severity:
        Fault severity multiplier (default 1.0).
    snr_db:
        Broadband AWGN signal-to-noise ratio in dB (set ``np.inf`` for no AWGN).
    seed:
        Deterministic RNG seed.
    bearing:
        Bearing geometry (defaults to ``SKF_6205``).
    include_mains_and_drift:
        If True, injects 50 Hz + 100 Hz mains hum and low-frequency drift.

    Returns
    -------
    t : np.ndarray
        Time vector in seconds, shape ``(N,)``.
    signal : np.ndarray
        Vibration waveform in g, shape ``(N,)``.
    metadata : dict
        Contains ``"fault_class"``, ``"rpm"``, ``"fs"``, ``"fault_freqs"``,
        ``"severity"``, ``"snr_db"``, and ``"clean_signal"``.
    """
    if fault_class not in FAULT_CLASSES:
        raise ValueError(
            f"Unknown fault_class '{fault_class}'. Expected one of {FAULT_CLASSES}."
        )

    rng = np.random.default_rng(seed)
    n_samples = int(round(fs * duration))
    t = np.arange(n_samples, dtype=np.float64) / fs
    fault_freqs = bearing.fault_frequencies(rpm)
    fr = fault_freqs["shaft"]

    phases = rng.uniform(0.0, 2.0 * np.pi, size=10)

    # Baseline mechanical shaft vibration
    clean = (
        0.16 * np.sin(2.0 * np.pi * fr * t + phases[0])
        + 0.04 * np.sin(2.0 * np.pi * 2.0 * fr * t + phases[1])
        + 0.02 * np.sin(2.0 * np.pi * 3.0 * fr * t + phases[2])
    )

    if fault_class == "healthy":
        pass
    elif fault_class == "unbalance":
        clean += (
            (1.35 * severity) * np.sin(2.0 * np.pi * fr * t + phases[0])
            + (0.10 * severity) * np.sin(2.0 * np.pi * 2.0 * fr * t + phases[1])
        )
    elif fault_class == "misalignment":
        clean += (
            (0.40 * severity) * np.sin(2.0 * np.pi * fr * t + phases[0])
            + (1.05 * severity) * np.sin(2.0 * np.pi * 2.0 * fr * t + phases[1])
            + (0.70 * severity) * np.sin(2.0 * np.pi * 3.0 * fr * t + phases[2])
            + (0.18 * severity) * np.sin(2.0 * np.pi * 4.0 * fr * t + phases[3])
        )
    elif fault_class == "bearing_outer_race":
        res_freq = 2800.0 + float(rng.uniform(-50.0, 50.0))
        impacts = _damped_impulse_train(
            n_samples=n_samples,
            fs=fs,
            impact_freq_hz=fault_freqs["bpfo"],
            resonance_hz=res_freq,
            decay_tau_s=0.0018,
            amplitude=1.95 * severity,
            rng=rng,
            slip_jitter_frac=0.004,
        )
        clean += impacts
    elif fault_class == "mechanical_looseness":
        for i, order in enumerate((0.5, 1.5, 2.5)):
            clean += (0.44 * severity / (1.0 + 0.22 * i)) * np.sin(
                2.0 * np.pi * (order * fr) * t + phases[4 + i]
            )
        for h in range(1, 7):
            clean += (0.36 * severity / (1.0 + 0.20 * (h - 1))) * np.sin(
                2.0 * np.pi * (h * fr) * t + phases[h % len(phases)]
            )
        clean += rng.normal(0.0, 0.22 * severity, size=n_samples)

    sig = clean.copy()

    # Broadband AWGN calibrated to requested snr_db
    if np.isfinite(snr_db):
        sig_power = float(np.mean(clean**2))
        noise_power = max(sig_power, 1e-6) / (10.0 ** (snr_db / 10.0))
        awgn_std = float(np.sqrt(noise_power))
        sig += rng.normal(0.0, awgn_std, size=n_samples)

    # Realistic industrial interference: 50 Hz mains + 100 Hz harmonic + low-freq drift
    if include_mains_and_drift:
        p50, p100, p_drift = rng.uniform(0.0, 2.0 * np.pi, size=3)
        mains_amp = float(rng.uniform(0.32, 0.55))
        h2_amp = float(rng.uniform(0.10, 0.20))
        drift_amp = float(rng.uniform(0.18, 0.32))
        drift_freq = float(rng.uniform(0.5, 1.5))
        sig += (
            mains_amp * np.sin(2.0 * np.pi * 50.0 * t + p50)
            + h2_amp * np.sin(2.0 * np.pi * 100.0 * t + p100)
            + drift_amp * np.sin(2.0 * np.pi * drift_freq * t + p_drift)
        )

    metadata: Dict[str, object] = {
        "fault_class": fault_class,
        "rpm": float(rpm),
        "fs": float(fs),
        "fault_freqs": fault_freqs,
        "severity": float(severity),
        "snr_db": float(snr_db),
    }
    return t, sig, metadata


def generate_dataset(
    samples_per_class: int = 80,
    fs: float = 12000.0,
    duration: float = 0.5,
    seed: int = 42,
    rpm_range: Tuple[float, float] = (1400.0, 2200.0),
    severity_range: Tuple[float, float] = (0.75, 1.35),
    snr_range_db: Tuple[float, float] = (8.0, 16.0),
) -> Tuple[List[np.ndarray], np.ndarray, List[Dict[str, object]]]:
    """Generate a balanced multi-class vibration dataset across varying RPM & noise.

    Returns
    -------
    signals : list[np.ndarray]
        Raw 1-D vibration waveforms.
    labels : np.ndarray
        Integer class indices in ``[0, len(FAULT_CLASSES) - 1]``.
    metadata_list : list[dict]
        Per-sample metadata dicts (including ``fault_class``, ``rpm``, ``fs``,
        and ``fault_freqs``).
    """
    rng = np.random.default_rng(seed)
    signals: List[np.ndarray] = []
    labels: List[int] = []
    metadata_list: List[Dict[str, object]] = []

    for class_idx, fault_class in enumerate(FAULT_CLASSES):
        for _ in range(samples_per_class):
            rpm = float(rng.uniform(rpm_range[0], rpm_range[1]))
            severity = float(rng.uniform(severity_range[0], severity_range[1]))
            snr_db = float(rng.uniform(snr_range_db[0], snr_range_db[1]))
            sample_seed = int(rng.integers(0, 2**31 - 1))

            _, sig, meta = generate_signal(
                fault_class=fault_class,
                rpm=rpm,
                fs=fs,
                duration=duration,
                severity=severity,
                snr_db=snr_db,
                seed=sample_seed,
            )
            signals.append(sig)
            labels.append(class_idx)
            metadata_list.append(meta)

    perm = rng.permutation(len(signals))
    signals_shuffled = [signals[i] for i in perm]
    labels_shuffled = np.asarray(labels, dtype=np.int64)[perm]
    metadata_shuffled = [metadata_list[i] for i in perm]
    return signals_shuffled, labels_shuffled, metadata_shuffled
