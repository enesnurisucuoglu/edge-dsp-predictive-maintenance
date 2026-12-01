"""Unit tests for DSP filters, stability, Bode/PZ analysis, and Hilbert envelope."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edge_dsp.filters import (
    apply_fir_filter,
    apply_sos_filter,
    compute_bode_and_pz,
    compute_envelope,
    design_bandpass_butterworth,
    design_fir_bandpass,
    design_notch_filter,
    measure_notch_attenuation_db,
    measure_snr_db,
    preprocess_signal,
)
from edge_dsp.simulator import generate_signal


class TestFilters(unittest.TestCase):
    def test_50hz_notch_attenuation_exceeds_30db(self) -> None:
        sos = design_notch_filter(f0=50.0, q=30.0, fs=12000.0)
        atten_db = measure_notch_attenuation_db(sos, f0=50.0, fs=12000.0)
        self.assertGreater(atten_db, 30.0)

    def test_100hz_notch_attenuation_exceeds_30db(self) -> None:
        sos = design_notch_filter(f0=100.0, q=30.0, fs=12000.0)
        atten_db = measure_notch_attenuation_db(sos, f0=100.0, fs=12000.0)
        self.assertGreater(atten_db, 30.0)

    def test_iir_filters_are_bibo_stable(self) -> None:
        sos_notch = design_notch_filter(f0=50.0, q=30.0, fs=12000.0)
        sos_bp = design_bandpass_butterworth(10.0, 5000.0, fs=12000.0, order=4)

        for sos in (sos_notch, sos_bp):
            res = compute_bode_and_pz(sos, fs=12000.0)
            self.assertEqual(
                set(res.keys()), {"freqs", "mag_db", "phase_deg", "zeros", "poles"}
            )
            self.assertTrue(np.all(np.abs(res["poles"]) < 1.0))

    def test_butterworth_passband_flatness_and_stopband(self) -> None:
        sos_bp = design_bandpass_butterworth(100.0, 3000.0, fs=12000.0, order=4)
        res = compute_bode_and_pz(sos_bp, fs=12000.0)
        freqs = res["freqs"]
        mag_db = res["mag_db"]

        passband = (freqs >= 250.0) & (freqs <= 2000.0)
        self.assertLess(float(np.max(np.abs(mag_db[passband]))), 0.5)

        stop_low = freqs <= 20.0
        self.assertLess(float(np.max(mag_db[stop_low])), -40.0)

    def test_fir_bandpass_linear_phase_symmetry_and_filtering(self) -> None:
        b = design_fir_bandpass(200.0, 2000.0, fs=12000.0, numtaps=129, window="hamming")
        self.assertEqual(len(b), 129)
        # Type-I symmetric FIR coefficients -> exact linear phase
        np.testing.assert_allclose(b, b[::-1], atol=1e-12)

        fs = 12000.0
        t = np.arange(int(fs)) / fs
        in_band = np.sin(2.0 * np.pi * 800.0 * t)
        out_band = np.sin(2.0 * np.pi * 4500.0 * t)
        y = apply_fir_filter(in_band + out_band, b, zero_phase=True)
        freqs = np.fft.rfftfreq(len(y), d=1.0 / fs)
        mag = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        idx_800 = int(np.argmin(np.abs(freqs - 800.0)))
        idx_4500 = int(np.argmin(np.abs(freqs - 4500.0)))
        self.assertGreater(mag[idx_800] / max(mag[idx_4500], 1e-12), 50.0)

    def test_preprocess_removes_mains_and_improves_snr(self) -> None:
        fs = 12000.0
        _, clean, _ = generate_signal(
            "unbalance",
            rpm=1800.0,
            fs=fs,
            duration=1.0,
            snr_db=np.inf,
            seed=21,
            include_mains_and_drift=False,
        )
        _, noisy, _ = generate_signal(
            "unbalance",
            rpm=1800.0,
            fs=fs,
            duration=1.0,
            snr_db=14.0,
            seed=21,
            include_mains_and_drift=True,
        )
        cleaned = preprocess_signal(noisy, fs=fs)
        snr_before = measure_snr_db(clean, noisy)
        snr_after = measure_snr_db(clean, cleaned)
        self.assertGreater(snr_after, snr_before + 3.0)

    def test_hilbert_envelope_extracts_bpfo(self) -> None:
        fs = 12000.0
        rpm = 1800.0
        _, sig, meta = generate_signal(
            "bearing_outer_race",
            rpm=rpm,
            fs=fs,
            duration=1.0,
            severity=1.2,
            snr_db=15.0,
            seed=42,
        )
        sig_clean = preprocess_signal(sig, fs=fs)
        env_t, env_freqs, env_mag = compute_envelope(
            sig_clean, fs=fs, band=(1500.0, 4500.0)
        )
        self.assertEqual(env_t.shape, sig.shape)
        self.assertEqual(env_freqs.shape, env_mag.shape)

        # Search dominant envelope peak in [20, 400] Hz
        search = (env_freqs >= 20.0) & (env_freqs <= 400.0)
        peak_hz = float(env_freqs[search][np.argmax(env_mag[search])])
        bpfo = meta["fault_freqs"]["bpfo"]
        self.assertAlmostEqual(peak_hz, bpfo, delta=2.0)

    def test_invalid_filter_cutoffs_raise(self) -> None:
        with self.assertRaises(ValueError):
            design_notch_filter(f0=7000.0, fs=12000.0)
        with self.assertRaises(ValueError):
            design_bandpass_butterworth(lowcut=500.0, highcut=200.0, fs=12000.0)
        with self.assertRaises(ValueError):
            design_fir_bandpass(lowcut=-10.0, highcut=1000.0, fs=12000.0)


if __name__ == "__main__":
    unittest.main()
