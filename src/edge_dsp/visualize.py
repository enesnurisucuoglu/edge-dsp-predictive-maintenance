"""Publication-grade dark-theme engineering visualizations for Edge-DSP diagnostics.

Generates high-DPI (180 DPI) diagnostic plots covering time/frequency signatures,
SOS IIR Bode & Z-plane pole-zero stability, Hilbert envelope demodulation,
STFT time-frequency spectrograms, and classifier/anomaly detection evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import signal

# ---------------------------------------------------------------------------
# Dark-slate engineering color palette
# ---------------------------------------------------------------------------
BG_DARK = "#0d1117"
AX_DARK = "#161b22"
GRID_COLOR = "#30363d"
SPINE_COLOR = "#3b434d"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"

ACCENT_CYAN = "#38bdf8"
ACCENT_EMERALD = "#34d399"
ACCENT_AMBER = "#fbbf24"
ACCENT_CORAL = "#f87171"
ACCENT_VIOLET = "#a78bfa"
ACCENT_PINK = "#f472b6"

CLASS_COLORS = [
    ACCENT_EMERALD,
    ACCENT_CYAN,
    ACCENT_AMBER,
    ACCENT_CORAL,
    ACCENT_VIOLET,
]

DPI = 180


def _apply_dark_style() -> None:
    """Configure global matplotlib aesthetics for crisp dark-theme figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": AX_DARK,
            "axes.edgecolor": SPINE_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.65,
            "legend.facecolor": "#1c2128",
            "legend.edgecolor": SPINE_COLOR,
            "legend.labelcolor": TEXT_PRIMARY,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "savefig.facecolor": BG_DARK,
            "savefig.edgecolor": BG_DARK,
        }
    )


def _style_axis(ax: plt.Axes, grid: bool = True) -> None:
    """Apply consistent spine and grid styling to an Axes object."""
    ax.set_facecolor(AX_DARK)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(0.9)
    if grid:
        ax.grid(True, which="major", color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.6)


def _single_sided_fft(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed single-sided FFT amplitude spectrum."""
    n = len(x)
    x_zm = x - np.mean(x)
    win = np.hanning(n)
    spec = np.fft.rfft(x_zm * win)
    mag = (2.0 / np.sum(win)) * np.abs(spec)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, mag


def _pretty_class_name(name: str) -> str:
    """Convert snake_case fault class name to clean display label."""
    return name.replace("_", " ").title()


def _save_figure(fig: plt.Figure, out_path: Union[str, Path]) -> Path:
    """Ensure parent directory exists and save figure at high DPI."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    return path


def plot_signals_and_fft(
    signals_by_class: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    fs: float,
    out_path: Union[str, Path],
) -> Path:
    """Plot time-domain waveforms and FFT spectra for each machinery fault class.

    Parameters
    ----------
    signals_by_class:
        Mapping from fault class name to ``(t, signal)`` arrays.
    fs:
        Sampling rate in Hz.
    out_path:
        Output PNG file path.
    """
    _apply_dark_style()
    class_items = list(signals_by_class.items())
    n_classes = len(class_items)

    fig, axes = plt.subplots(
        n_classes,
        2,
        figsize=(14.0, max(2.3 * n_classes, 6.0)),
        gridspec_kw={"width_ratios": [1.0, 1.15], "hspace": 0.42, "wspace": 0.18},
    )
    if n_classes == 1:
        axes = np.asarray([axes])

    fig.suptitle(
        "Rotating Machinery Vibration Signatures — Time Domain vs. FFT Spectrum",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.995,
    )

    for idx, (cls_name, (t, sig)) in enumerate(class_items):
        color = CLASS_COLORS[idx % len(CLASS_COLORS)]
        ax_t = axes[idx, 0]
        ax_f = axes[idx, 1]
        _style_axis(ax_t)
        _style_axis(ax_f)

        # Zoom time domain to first 0.15 s so oscillations & impacts are readable
        t_max = min(float(t[-1]), 0.15)
        mask_t = t <= t_max
        ax_t.plot(t[mask_t] * 1000.0, sig[mask_t], color=color, linewidth=0.95, alpha=0.92)
        ax_t.set_xlim(0.0, t_max * 1000.0)
        ax_t.set_ylabel("Accel (g)")
        rms = float(np.sqrt(np.mean(sig**2)))
        peak = float(np.max(np.abs(sig)))
        kurt = float(np.mean(((sig - np.mean(sig)) / (np.std(sig) + 1e-12)) ** 4))
        ax_t.set_title(
            f"{_pretty_class_name(cls_name)}  (Time Waveform)",
            loc="left",
            fontsize=10.0,
            fontweight="bold",
            color=color,
        )
        ax_t.text(
            0.985,
            0.88,
            f"RMS: {rms:.2f} g | Peak: {peak:.2f} g | Kurt: {kurt:.1f}",
            transform=ax_t.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            color=TEXT_PRIMARY,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_DARK, edgecolor=SPINE_COLOR, alpha=0.88),
        )

        # FFT amplitude spectrum (0 to 3600 Hz to show both shaft harmonics and 2.8 kHz resonance)
        freqs, mag = _single_sided_fft(sig, fs)
        f_lim = min(3600.0, 0.48 * fs)
        mask_f = freqs <= f_lim
        ax_f.plot(freqs[mask_f], mag[mask_f], color=color, linewidth=1.0, alpha=0.95)
        ax_f.fill_between(freqs[mask_f], 0.0, mag[mask_f], color=color, alpha=0.14)
        ax_f.set_xlim(0.0, f_lim)
        ax_f.set_ylim(bottom=0.0)
        ax_f.set_ylabel("Amplitude (g)")
        dom_idx = int(np.argmax(mag[mask_f]))
        dom_freq = float(freqs[mask_f][dom_idx])
        ax_f.set_title(
            f"{_pretty_class_name(cls_name)}  (FFT — Peak @ {dom_freq:.1f} Hz)",
            loc="left",
            fontsize=10.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

        if idx == n_classes - 1:
            ax_t.set_xlabel("Time (ms)")
            ax_f.set_xlabel("Frequency (Hz)")

    return _save_figure(fig, out_path)


def plot_filter_bode_and_pz(
    bode_notch: Dict[str, object],
    bode_bp: Dict[str, object],
    out_path: Union[str, Path],
) -> Path:
    """Plot Bode magnitude/phase responses and Z-plane pole-zero maps for SOS IIR filters.

    Parameters
    ----------
    bode_notch:
        Dict with keys ``freqs``, ``mag_db``, ``phase_deg``, ``zeros``, ``poles``
        (and optional ``max_pole_radius``, ``is_stable``).
    bode_bp:
        Same structure for the Butterworth band-pass SOS filter.
    out_path:
        Output PNG file path.
    """
    _apply_dark_style()
    fig = plt.figure(figsize=(14.0, 8.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.45, 1.0], hspace=0.34, wspace=0.22)

    ax_mag = fig.add_subplot(gs[0, 0])
    ax_phase = fig.add_subplot(gs[1, 0], sharex=ax_mag)
    ax_pz_notch = fig.add_subplot(gs[0, 1])
    ax_pz_bp = fig.add_subplot(gs[1, 1])

    for ax in (ax_mag, ax_phase, ax_pz_notch, ax_pz_bp):
        _style_axis(ax)

    f_n = np.asarray(bode_notch["freqs"], dtype=np.float64)
    m_n = np.asarray(bode_notch["mag_db"], dtype=np.float64)
    p_n = np.asarray(bode_notch["phase_deg"], dtype=np.float64)

    f_b = np.asarray(bode_bp["freqs"], dtype=np.float64)
    m_b = np.asarray(bode_bp["mag_db"], dtype=np.float64)
    p_b = np.asarray(bode_bp["phase_deg"], dtype=np.float64)

    # Mask DC (0 Hz) for log-frequency axis
    mask_n = f_n >= 1.0
    mask_b = f_b >= 1.0

    # Magnitude Bode plot
    ax_mag.semilogx(f_n[mask_n], m_n[mask_n], color=ACCENT_CORAL, linewidth=1.6, label="50/100 Hz IIR Notch SOS (Q=30)")
    ax_mag.semilogx(f_b[mask_b], m_b[mask_b], color=ACCENT_CYAN, linewidth=1.6, label="4th-Order Butterworth BP SOS (5–4500 Hz)")
    ax_mag.axhline(-3.0, color=TEXT_MUTED, linestyle=":", linewidth=0.9, label="-3 dB Cutoff")
    for f_mark, lbl in ((50.0, "50 Hz"), (100.0, "100 Hz")):
        ax_mag.axvline(f_mark, color=ACCENT_AMBER, linestyle="--", linewidth=0.8, alpha=0.65)
        ax_mag.text(f_mark * 1.06, -54.0, lbl, color=ACCENT_AMBER, fontsize=8.0, rotation=90, va="bottom")
    ax_mag.set_ylim(-60.0, 5.0)
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_title("Bode Magnitude Response (SOS Biquad Cascade)", fontweight="bold")
    ax_mag.legend(loc="lower left", fontsize=8.3, framealpha=0.9)

    # Phase Bode plot
    ax_phase.semilogx(f_n[mask_n], p_n[mask_n], color=ACCENT_CORAL, linewidth=1.3, alpha=0.9, label="Notch SOS")
    ax_phase.semilogx(f_b[mask_b], p_b[mask_b], color=ACCENT_CYAN, linewidth=1.3, alpha=0.9, label="Butterworth BP SOS")
    ax_phase.set_xlabel("Frequency (Hz, log scale)")
    ax_phase.set_ylabel("Phase (deg)")
    ax_phase.set_title("Unwrapped Phase Response", fontweight="bold")
    ax_phase.legend(loc="lower left", fontsize=8.3, framealpha=0.9)

    # Z-Plane helper
    theta = np.linspace(0.0, 2.0 * np.pi, 360)
    uc_x, uc_y = np.cos(theta), np.sin(theta)

    def _draw_pz(ax: plt.Axes, data: Dict[str, object], title: str, accent: str) -> None:
        z = np.asarray(data["zeros"], dtype=np.complex128)
        p = np.asarray(data["poles"], dtype=np.complex128)
        r_max = float(data.get("max_pole_radius", np.max(np.abs(p)) if len(p) else 0.0))
        stable = bool(data.get("is_stable", r_max < 1.0))

        ax.fill(uc_x, uc_y, color=ACCENT_EMERALD, alpha=0.05)
        ax.plot(uc_x, uc_y, color=TEXT_MUTED, linestyle="--", linewidth=1.0, label="Unit Circle |z|=1")
        ax.axhline(0.0, color=GRID_COLOR, linewidth=0.7)
        ax.axvline(0.0, color=GRID_COLOR, linewidth=0.7)

        if len(z) > 0:
            ax.scatter(
                z.real,
                z.imag,
                marker="o",
                s=52,
                facecolors="none",
                edgecolors=ACCENT_AMBER,
                linewidths=1.5,
                label=f"Zeros ({len(z)})",
                zorder=4,
            )
        if len(p) > 0:
            ax.scatter(
                p.real,
                p.imag,
                marker="x",
                s=56,
                color=accent,
                linewidths=1.7,
                label=f"Poles ({len(p)})",
                zorder=5,
            )

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_xlabel("Re(z)")
        ax.set_ylabel("Im(z)")
        ax.set_title(title, fontweight="bold")
        status_color = ACCENT_EMERALD if stable else ACCENT_CORAL
        status_txt = f"max|p| = {r_max:.4f} ({'BIBO STABLE' if stable else 'UNSTABLE'})"
        ax.text(
            0.03,
            0.04,
            status_txt,
            transform=ax.transAxes,
            fontsize=8.0,
            fontweight="bold",
            color=status_color,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_DARK, edgecolor=status_color, alpha=0.9),
        )
        ax.legend(loc="upper left", fontsize=7.6, framealpha=0.88)

    _draw_pz(ax_pz_notch, bode_notch, "Z-Plane: 50/100 Hz Notch SOS", ACCENT_CORAL)
    _draw_pz(ax_pz_bp, bode_bp, "Z-Plane: 4th-Order Butterworth BP SOS", ACCENT_CYAN)

    fig.suptitle(
        "Digital Filter Analysis — Bode Response & Z-Plane BIBO Stability",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    return _save_figure(fig, out_path)


def plot_envelope_demodulation(
    t: np.ndarray,
    raw_sig: np.ndarray,
    env_freqs: np.ndarray,
    env_mag: np.ndarray,
    bpfo_hz: float,
    out_path: Union[str, Path],
) -> Path:
    """Visualize Hilbert envelope demodulation extracting BPFO harmonics from noisy vibration.

    Parameters
    ----------
    t:
        Time axis in seconds.
    raw_sig:
        Raw noisy bearing outer-race vibration signal.
    env_freqs:
        Envelope spectrum frequency axis (Hz).
    env_mag:
        Envelope spectrum magnitude.
    bpfo_hz:
        Theoretical Ball Pass Frequency Outer race (Hz).
    out_path:
        Output PNG file path.
    """
    _apply_dark_style()
    fs = 1.0 / float(np.median(np.diff(t)))

    fig, axes = plt.subplots(3, 1, figsize=(13.0, 9.2), gridspec_kw={"hspace": 0.38})
    for ax in axes:
        _style_axis(ax)

    # Panel 1: Raw noisy waveform (zoomed 0 - 0.20 s)
    t_lim = min(float(t[-1]), 0.20)
    mask_t = t <= t_lim
    axes[0].plot(t[mask_t] * 1000.0, raw_sig[mask_t], color=ACCENT_CYAN, linewidth=0.85, alpha=0.9)
    axes[0].set_xlim(0.0, t_lim * 1000.0)
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Accel (g)")
    axes[0].set_title(
        "1. Raw Bearing Outer-Race Accelerometer Signal (Contaminated with 50/100 Hz Hum & Drift)",
        loc="left",
        fontweight="bold",
    )

    # Panel 2: Raw FFT highlighting resonance carrier band (1800 - 4000 Hz)
    raw_f, raw_m = _single_sided_fft(raw_sig, fs)
    f_max_raw = min(4500.0, 0.48 * fs)
    mask_rf = raw_f <= f_max_raw
    axes[1].plot(raw_f[mask_rf], raw_m[mask_rf], color=TEXT_MUTED, linewidth=0.95, alpha=0.9, label="Raw FFT Spectrum")
    axes[1].axvspan(1800.0, 4000.0, color=ACCENT_VIOLET, alpha=0.16, label="Demodulation Resonance Band (1.8–4.0 kHz)")
    axes[1].axvline(bpfo_hz, color=ACCENT_AMBER, linestyle=":", linewidth=1.1, label=f"BPFO ({bpfo_hz:.1f} Hz) — Buried in Low-Freq Noise")
    axes[1].set_xlim(0.0, f_max_raw)
    axes[1].set_ylim(bottom=0.0)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Amplitude (g)")
    axes[1].set_title(
        "2. Raw FFT Spectrum — Bearing Fault Energy Modulates High-Frequency Structural Resonance (~2.8 kHz)",
        loc="left",
        fontweight="bold",
    )
    axes[1].legend(loc="upper right", fontsize=8.4, framealpha=0.9)

    # Panel 3: Hilbert Envelope Spectrum with 1x..4x BPFO harmonics
    env_f_max = min(max(4.8 * bpfo_hz, 450.0), float(env_freqs[-1]))
    mask_ef = env_freqs <= env_f_max
    axes[2].plot(env_freqs[mask_ef], env_mag[mask_ef], color=ACCENT_EMERALD, linewidth=1.35, label="Hilbert Envelope Spectrum")
    axes[2].fill_between(env_freqs[mask_ef], 0.0, env_mag[mask_ef], color=ACCENT_EMERALD, alpha=0.16)

    y_top = float(np.max(env_mag[mask_ef])) * 1.18 if np.any(mask_ef) else 1.0
    for k in range(1, 5):
        fk = k * bpfo_hz
        if fk < env_f_max:
            axes[2].axvline(fk, color=ACCENT_CORAL, linestyle="--", linewidth=1.15, alpha=0.85)
            axes[2].text(
                fk + 3.0,
                y_top * 0.90,
                f"{k}×BPFO\n({fk:.1f} Hz)",
                color=ACCENT_CORAL,
                fontsize=8.2,
                fontweight="bold",
                va="top",
            )

    axes[2].set_xlim(0.0, env_f_max)
    axes[2].set_ylim(0.0, y_top)
    axes[2].set_xlabel("Envelope Frequency (Hz)")
    axes[2].set_ylabel("Envelope Amp (g)")
    axes[2].set_title(
        f"3. Hilbert Envelope Spectrum — Crisp BPFO Harmonics Extracted (SKF 6205 BPFO = {bpfo_hz:.2f} Hz)",
        loc="left",
        fontweight="bold",
        color=ACCENT_EMERALD,
    )
    axes[2].legend(loc="upper right", fontsize=8.4, framealpha=0.9)

    fig.suptitle(
        "Hilbert Transform Envelope Demodulation for Early Bearing Spall Detection",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    return _save_figure(fig, out_path)


def plot_stft_comparison(
    healthy_sig: np.ndarray,
    fault_sig: np.ndarray,
    fs: float,
    out_path: Union[str, Path],
) -> Path:
    """Plot side-by-side STFT time-frequency spectrograms (Healthy vs. Bearing Fault)."""
    _apply_dark_style()

    nperseg = min(256, len(healthy_sig), len(fault_sig))
    noverlap = int(0.85 * nperseg)

    f_h, t_h, z_h = signal.stft(healthy_sig, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
    f_f, t_f, z_f = signal.stft(fault_sig, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)

    db_h = 20.0 * np.log10(np.maximum(np.abs(z_h), 1e-6))
    db_f = 20.0 * np.log10(np.maximum(np.abs(z_f), 1e-6))

    vmax = float(max(np.percentile(db_h, 99.5), np.percentile(db_f, 99.5)))
    vmin = vmax - 55.0

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax in axes:
        _style_axis(ax, grid=False)

    f_lim = min(4500.0, 0.5 * fs)

    axes[0].pcolormesh(t_h, f_h, db_h, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax)
    axes[0].set_ylim(0.0, f_lim)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    axes[0].set_title("Healthy Baseline — Quiet High-Frequency Band", fontweight="bold", color=ACCENT_EMERALD)

    mesh = axes[1].pcolormesh(t_f, f_f, db_f, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax)
    axes[1].set_ylim(0.0, f_lim)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Outer-Race Bearing Fault — Periodic ~2.8 kHz Impact Bursts", fontweight="bold", color=ACCENT_CORAL)
    axes[1].axhline(2800.0, color=ACCENT_CYAN, linestyle="--", linewidth=0.9, alpha=0.8)
    axes[1].text(
        float(t_f[-1]) * 0.03,
        2920.0,
        "Structural Resonance (~2.8 kHz)",
        color=ACCENT_CYAN,
        fontsize=8.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_DARK, edgecolor=ACCENT_CYAN, alpha=0.8),
    )

    cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), pad=0.02, aspect=28)
    cbar.set_label("STFT Magnitude (dB)", color=TEXT_PRIMARY)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_MUTED)

    fig.suptitle(
        "Short-Time Fourier Transform (STFT) Time-Frequency Comparison",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    return _save_figure(fig, out_path)


def plot_confusion_and_anomaly(
    cm: np.ndarray,
    class_names: Sequence[str],
    normal_scores: np.ndarray,
    anomaly_scores: np.ndarray,
    threshold: float,
    out_path: Union[str, Path],
) -> Path:
    """Plot classifier confusion matrix alongside Mahalanobis anomaly score separation.

    Parameters
    ----------
    cm:
        Confusion matrix of shape ``(C, C)`` (rows = true, cols = predicted).
    class_names:
        Ordered class display names.
    normal_scores:
        Anomaly scores (Mahalanobis distances) for in-distribution test samples.
    anomaly_scores:
        Anomaly scores for unseen out-of-distribution fault samples.
    threshold:
        Decision threshold separating known classes from anomalies.
    out_path:
        Output PNG file path.
    """
    _apply_dark_style()
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_arr / row_sums
    overall_acc = float(np.trace(cm_arr) / max(np.sum(cm_arr), 1.0))

    fig, (ax_cm, ax_anom) = plt.subplots(
        1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28}
    )
    _style_axis(ax_cm, grid=False)
    _style_axis(ax_anom, grid=True)

    # Custom dark-slate to neon-cyan colormap
    cm_cmap = LinearSegmentedColormap.from_list(
        "dark_cyan", ["#161b22", "#164e63", "#0284c7", "#38bdf8"]
    )
    ax_cm.imshow(cm_norm, interpolation="nearest", cmap=cm_cmap, vmin=0.0, vmax=1.0)

    labels = [_pretty_class_name(c) for c in class_names]
    ticks = np.arange(len(labels))
    ax_cm.set_xticks(ticks)
    ax_cm.set_yticks(ticks)
    ax_cm.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax_cm.set_yticklabels(labels, fontsize=8.5)
    ax_cm.set_xlabel("Predicted Class", fontweight="bold")
    ax_cm.set_ylabel("True Class", fontweight="bold")
    ax_cm.set_title(
        f"Edge MLP Confusion Matrix (Test Acc: {overall_acc * 100.0:.2f}%)",
        fontweight="bold",
    )

    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = int(round(cm_arr[i, j]))
            pct = cm_norm[i, j] * 100.0
            txt_color = "#0d1117" if cm_norm[i, j] > 0.58 else TEXT_PRIMARY
            ax_cm.text(
                j,
                i,
                f"{val}\n({pct:.0f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.2,
                fontweight="bold" if i == j else "normal",
            )

    # Anomaly score histogram (use log10 scale if dynamic range is wide)
    norm_s = np.asarray(normal_scores, dtype=np.float64)
    anom_s = np.asarray(anomaly_scores, dtype=np.float64)
    all_s = np.concatenate([norm_s, anom_s, np.array([threshold])])
    pos_min = float(np.min(all_s[all_s > 0])) if np.any(all_s > 0) else 1e-3
    use_log = (float(np.max(all_s)) / max(pos_min, 1e-6)) > 12.0

    if use_log:
        lo = np.log10(max(pos_min * 0.8, 1e-3))
        hi = np.log10(max(float(np.max(all_s)) * 1.15, pos_min * 10.0))
        bins = np.logspace(lo, hi, 32)
        ax_anom.set_xscale("log")
    else:
        lo = max(0.0, float(np.min(all_s)) * 0.9)
        hi = float(np.max(all_s)) * 1.1
        bins = np.linspace(lo, hi, 32)

    ax_anom.hist(
        norm_s,
        bins=bins,
        alpha=0.65,
        color=ACCENT_EMERALD,
        edgecolor=BG_DARK,
        linewidth=0.6,
        label=f"Known Operating States (n={len(norm_s)})",
    )
    ax_anom.hist(
        anom_s,
        bins=bins,
        alpha=0.68,
        color=ACCENT_CORAL,
        edgecolor=BG_DARK,
        linewidth=0.6,
        label=f"Unseen OOD Fault (n={len(anom_s)})",
    )
    ax_anom.axvline(
        threshold,
        color=ACCENT_AMBER,
        linestyle="--",
        linewidth=1.8,
        label=f"Decision Threshold ({threshold:.2f})",
    )

    # Compute AUROC & F1 inline for clean annotation
    y_true = np.concatenate([np.zeros(len(norm_s)), np.ones(len(anom_s))])
    scores = np.concatenate([norm_s, anom_s])
    # Exact rank-based AUROC
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos > 0 and n_neg > 0:
        auroc = float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        auroc = 0.0
    tp = int(np.sum(anom_s >= threshold))
    fp = int(np.sum(norm_s >= threshold))
    fn = int(np.sum(anom_s < threshold))
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)

    ax_anom.text(
        0.97,
        0.72,
        f"AUROC: {auroc:.4f}\nF1 @ Thr: {f1:.4f}",
        transform=ax_anom.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=ACCENT_AMBER, alpha=0.92),
    )

    ax_anom.set_xlabel("Mahalanobis Distance Score" + (" (log scale)" if use_log else ""))
    ax_anom.set_ylabel("Sample Count")
    ax_anom.set_title("Unsupervised Out-of-Distribution Anomaly Detection", fontweight="bold")
    ax_anom.legend(loc="upper right", fontsize=8.3, framealpha=0.9)

    fig.suptitle(
        "Edge Model Evaluation — Fault Classification & Unseen Anomaly Rejection",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    return _save_figure(fig, out_path)
