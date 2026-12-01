"""Unit tests for the rotating machinery and SKF 6205 bearing vibration simulator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edge_dsp.simulator import (
    BearingGeometry,
    FAULT_CLASSES,
    SKF_6205,
    generate_dataset,
    generate_signal,
)


class TestSimulator(unittest.TestCase):
    def test_skf_6205_kinematic_frequencies_at_1800_rpm(self) -> None:
        freqs = SKF_6205.fault_frequencies(1800.0)
        self.assertEqual(set(freqs.keys()), {"shaft", "bpfo", "bpfi", "bsf", "ftf"})
        self.assertAlmostEqual(freqs["shaft"], 30.0, places=6)
        # Theoretical SKF 6205 ratios: BPFO ~ 3.5848 * fr, BPFI ~ 5.4152 * fr
        self.assertAlmostEqual(freqs["bpfo"], 3.5847848360655736 * 30.0, places=4)
        self.assertAlmostEqual(freqs["bpfi"], 5.415215163934426 * 30.0, places=4)
        self.assertAlmostEqual(freqs["bpfo"] + freqs["bpfi"], 9.0 * 30.0, places=6)
        self.assertAlmostEqual(freqs["ftf"] * 9.0, freqs["bpfo"], places=6)
        self.assertGreater(freqs["bsf"], 2.0 * 30.0)

    def test_invalid_rpm_and_fault_class_raise(self) -> None:
        with self.assertRaises(ValueError):
            BearingGeometry().fault_frequencies(0.0)
        with self.assertRaises(ValueError):
            BearingGeometry().fault_frequencies(-100.0)
        with self.assertRaises(ValueError):
            generate_signal("nonexistent_fault")

    def test_unbalance_1x_fft_peak_alignment(self) -> None:
        rpm = 1800.0  # f_r = 30.0 Hz
        fs = 12000.0
        _, sig, meta = generate_signal(
            "unbalance",
            rpm=rpm,
            fs=fs,
            duration=1.0,
            snr_db=np.inf,
            seed=10,
            include_mains_and_drift=False,
        )
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        mag = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
        peak_hz = float(freqs[np.argmax(mag)])
        self.assertAlmostEqual(peak_hz, meta["fault_freqs"]["shaft"], delta=1.0)

    def test_misalignment_2x_and_3x_harmonics_present(self) -> None:
        rpm = 1500.0  # f_r = 25.0 Hz -> 2X = 50 Hz, 3X = 75 Hz; test at 1800 RPM -> 60, 90 Hz
        rpm = 1800.0
        fs = 12000.0
        _, sig, meta = generate_signal(
            "misalignment",
            rpm=rpm,
            fs=fs,
            duration=1.0,
            snr_db=np.inf,
            seed=11,
            include_mains_and_drift=False,
        )
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        mag = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
        fr = meta["fault_freqs"]["shaft"]
        peak_hz = float(freqs[np.argmax(mag)])
        # Dominant peak in misalignment is 2X (60 Hz)
        self.assertAlmostEqual(peak_hz, 2.0 * fr, delta=1.0)
        # 3X (90 Hz) should also be strong (> 50% of 2X peak)
        idx_2x = int(np.argmin(np.abs(freqs - 2.0 * fr)))
        idx_3x = int(np.argmin(np.abs(freqs - 3.0 * fr)))
        self.assertGreater(mag[idx_3x], 0.5 * mag[idx_2x])

    def test_bearing_outer_race_high_frequency_resonance(self) -> None:
        fs = 12000.0
        _, sig_b, _ = generate_signal(
            "bearing_outer_race",
            rpm=1800.0,
            fs=fs,
            duration=1.0,
            snr_db=20.0,
            seed=7,
            include_mains_and_drift=False,
        )
        _, sig_h, _ = generate_signal(
            "healthy",
            rpm=1800.0,
            fs=fs,
            duration=1.0,
            snr_db=20.0,
            seed=7,
            include_mains_and_drift=False,
        )
        freqs = np.fft.rfftfreq(len(sig_b), d=1.0 / fs)
        hf_mask = (freqs >= 2200.0) & (freqs <= 3400.0)
        e_b = float(np.sum(np.abs(np.fft.rfft(sig_b))[hf_mask] ** 2))
        e_h = float(np.sum(np.abs(np.fft.rfft(sig_h))[hf_mask] ** 2))
        self.assertGreater(e_b, 20.0 * e_h)

    def test_determinism_with_seed(self) -> None:
        t1, s1, m1 = generate_signal("mechanical_looseness", rpm=1740.0, seed=123)
        t2, s2, m2 = generate_signal("mechanical_looseness", rpm=1740.0, seed=123)
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(s1, s2)
        self.assertEqual(m1["fault_freqs"], m2["fault_freqs"])

    def test_mains_hum_injected_when_enabled(self) -> None:
        fs = 12000.0
        _, sig_mains, _ = generate_signal(
            "healthy", rpm=1800.0, fs=fs, duration=1.0, snr_db=np.inf, seed=5, include_mains_and_drift=True
        )
        freqs = np.fft.rfftfreq(len(sig_mains), d=1.0 / fs)
        mag = np.abs(np.fft.rfft(sig_mains * np.hanning(len(sig_mains))))
        idx_50 = int(np.argmin(np.abs(freqs - 50.0)))
        idx_30 = int(np.argmin(np.abs(freqs - 30.0)))
        self.assertGreater(mag[idx_50], mag[idx_30])

    def test_generate_dataset_balance_and_metadata(self) -> None:
        signals, labels, meta_list = generate_dataset(
            samples_per_class=6, fs=12000.0, duration=0.25, seed=99
        )
        expected_total = 6 * len(FAULT_CLASSES)
        self.assertEqual(len(signals), expected_total)
        self.assertEqual(labels.shape, (expected_total,))
        self.assertEqual(len(meta_list), expected_total)
        for cls_idx in range(len(FAULT_CLASSES)):
            self.assertEqual(int(np.sum(labels == cls_idx)), 6)
        sample_meta = meta_list[0]
        for key in ("fault_class", "rpm", "fs", "fault_freqs"):
            self.assertIn(key, sample_meta)


if __name__ == "__main__":
    unittest.main()
