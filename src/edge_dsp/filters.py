"""Digital signal processing, IIR/FIR filter design, and Hilbert envelope demodulation.

All IIR filters are synthesized in Second-Order Sections (SOS) form for numerical
stability and direct biquad mapping to Cortex-M / DSP microcontrollers.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import signal as sp_signal


def design_notch_filter(
    f0: float = 50.0,
    q: float = 30.0,
    fs: float = 12000.0,
) -> np.ndarray:
    """Design a single-frequency IIR notch filter in SOS form."""
    if not (0.0 < f0 < 0.5 * fs):
        raise ValueError(f"Notch frequency {f0} Hz must be in (0, {0.5 * fs}) Hz.")
    b, a = sp_signal.iirnotch(w0=f0, Q=q, fs=fs)
    return sp_signal.tf2sos(b, a)


def design_bandpass_butterworth(
    lowcut: float,
    highcut: float,
    fs: float = 12000.0,
    order: int = 4,
) -> np.ndarray:
    """Design a numerically stable Butterworth band-pass filter in SOS form."""
    if not (0.0 < lowcut < highcut < 0.5 * fs):
        raise ValueError(
            f"Invalid bandpass cutoffs ({lowcut}, {highcut}) for fs={fs} Hz."
        )
    return sp_signal.butter(
        order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos"
    )


def design_fir_bandpass(
    lowcut: float,
    highcut: float,
    fs: float = 12000.0,
    numtaps: int = 129,
    window: str = "hamming",
) -> np.ndarray:
    """Design a linear-phase windowed-sinc FIR band-pass filter."""
    if not (0.0 < lowcut < highcut < 0.5 * fs):
        raise ValueError(
            f"Invalid FIR bandpass cutoffs ({lowcut}, {highcut}) for fs={fs} Hz."
        )
    if numtaps % 2 == 0:
        numtaps += 1
    return sp_signal.firwin(
        numtaps=numtaps,
        cutoff=[lowcut, highcut],
        pass_zero=False,
        fs=fs,
        window=window,
    )


def apply_sos_filter(
    signal: np.ndarray,
    sos: np.ndarray,
    zero_phase: bool = True,
) -> np.ndarray:
    """Apply an SOS IIR filter (zero-phase forward-backward or causal real-time)."""
    x = np.asarray(signal, dtype=np.float64)
    if zero_phase:
        return sp_signal.sosfiltfilt(sos, x)
    return sp_signal.sosfilt(sos, x)


def apply_fir_filter(
    signal: np.ndarray,
    b: np.ndarray,
    zero_phase: bool = True,
) -> np.ndarray:
    """Apply an FIR filter (zero-phase or causal linear-phase)."""
    x = np.asarray(signal, dtype=np.float64)
    if zero_phase:
        return sp_signal.filtfilt(b, [1.0], x)
    return sp_signal.lfilter(b, [1.0], x)


def preprocess_signal(
    signal: np.ndarray,
    fs: float = 12000.0,
) -> np.ndarray:
    """Cascade 50 Hz + 100 Hz mains notch filters and a 10-5000 Hz Butterworth bandpass."""
    sos_50 = design_notch_filter(f0=50.0, q=30.0, fs=fs)
    sos_100 = design_notch_filter(f0=100.0, q=30.0, fs=fs)
    sos_bp = design_bandpass_butterworth(lowcut=10.0, highcut=5000.0, fs=fs, order=4)
    sos_cascade = np.vstack([sos_50, sos_100, sos_bp])
    return apply_sos_filter(signal, sos_cascade, zero_phase=True)


def compute_envelope(
    signal: np.ndarray,
    fs: float = 12000.0,
    band: Tuple[float, float] = (1500.0, 4500.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform Hilbert Transform envelope demodulation for bearing fault extraction.

    1. Band-pass isolates the high-frequency bearing structural resonance band.
    2. Computes the analytic signal via Hilbert transform: z(t) = x_bp(t) + j H{x_bp(t)}.
    3. Extracts instantaneous amplitude envelope |z(t)| with DC offset removed.
    4. Computes single-sided Hann-windowed FFT magnitude of the envelope.

    Returns
    -------
    envelope_time : np.ndarray
        Time-domain zero-mean envelope waveform.
    freqs : np.ndarray
        Frequency axis (Hz) of the envelope spectrum.
    envelope_mag : np.ndarray
        Single-sided amplitude spectrum of the envelope.
    """
    sos_res = design_bandpass_butterworth(
        lowcut=band[0], highcut=band[1], fs=fs, order=4
    )
    x_bp = apply_sos_filter(signal, sos_res, zero_phase=True)
    analytic = sp_signal.hilbert(x_bp)
    envelope_time = np.abs(analytic)
    envelope_time = envelope_time - np.mean(envelope_time)

    n = envelope_time.shape[0]
    win = np.hanning(n)
    win_norm = float(np.sum(win))
    spec = np.fft.rfft(envelope_time * win)
    envelope_mag = (2.0 / win_norm) * np.abs(spec)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return envelope_time, freqs, envelope_mag


def compute_bode_and_pz(
    sos: np.ndarray,
    fs: float = 12000.0,
    worN: int = 4096,
) -> Dict[str, np.ndarray]:
    """Compute Bode magnitude/phase response and Z-plane poles/zeros from SOS."""
    freqs, h = sp_signal.sosfreqz(sos, worN=worN, fs=fs)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    phase_deg = np.rad2deg(np.unwrap(np.angle(h)))
    zeros, poles, _ = sp_signal.sos2zpk(sos)
    return {
        "freqs": freqs,
        "mag_db": mag_db,
        "phase_deg": phase_deg,
        "zeros": zeros,
        "poles": poles,
    }


def measure_notch_attenuation_db(
    sos: np.ndarray,
    f0: float = 50.0,
    fs: float = 12000.0,
) -> float:
    """Measure steady-state empirical attenuation (positive dB) of a pure tone at f0."""
    n_samples = int(round(4.0 * fs))
    t = np.arange(n_samples, dtype=np.float64) / fs
    tone = np.sin(2.0 * np.pi * f0 * t)
    filtered = apply_sos_filter(tone, sos, zero_phase=True)
    trim = int(0.25 * n_samples)
    rms_in = float(np.sqrt(np.mean(tone[trim:-trim] ** 2)))
    rms_out = float(np.sqrt(np.mean(filtered[trim:-trim] ** 2)))
    return float(20.0 * np.log10(max(rms_in, 1e-15) / max(rms_out, 1e-15)))


def measure_snr_db(clean: np.ndarray, test_signal: np.ndarray) -> float:
    """Measure signal-to-noise ratio (dB) relative to a clean reference."""
    clean_arr = np.asarray(clean, dtype=np.float64)
    test_arr = np.asarray(test_signal, dtype=np.float64)
    noise = test_arr - clean_arr
    p_sig = float(np.mean(clean_arr**2))
    p_noise = float(np.mean(noise**2))
    return float(10.0 * np.log10(max(p_sig, 1e-18) / max(p_noise, 1e-18)))
