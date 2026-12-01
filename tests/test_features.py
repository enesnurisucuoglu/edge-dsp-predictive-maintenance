"""Unit tests for time, frequency, and Hilbert envelope feature extraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edge_dsp.features import (
    FEATURE_NAMES,
    extract_feature_matrix,
    extract_features,
)
from edge_dsp.simulator import FAULT_CLASSES, generate_dataset, generate_signal


class TestFeatures(unittest.TestCase):
    def test_feature_names_contract(self) -> None:
        self.assertIsInstance(FEATURE_NAMES, list)
        self.assertEqual(len(FEATURE_NAMES), 18)
        self.assertEqual(len(set(FEATURE_NAMES)), 18)

    def test_extract_features_shape_dtype_and_finiteness(self) -> None:
        for idx, cls in enumerate(FAULT_CLASSES):
            _, sig, meta = generate_signal(cls, rpm=1800.0, fs=12000.0, duration=0.5, seed=idx)
            vec = extract_features(sig, fs=12000.0, rpm=meta["rpm"])
            self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
            self.assertEqual(vec.dtype, np.float64)
            self.assertTrue(np.all(np.isfinite(vec)), f"Non-finite features for {cls}")

    def test_unbalance_dominates_1x_energy_ratio(self) -> None:
        _, s_healthy, _ = generate_signal("healthy", rpm=1800.0, seed=101)
        _, s_unbal, _ = generate_signal("unbalance", rpm=1800.0, seed=101)
        f_h = extract_features(s_healthy, fs=12000.0, rpm=1800.0)
        f_u = extract_features(s_unbal, fs=12000.0, rpm=1800.0)
        i_1x = FEATURE_NAMES.index("energy_1x_ratio")
        i_rms = FEATURE_NAMES.index("rms")
        self.assertGreater(f_u[i_1x], f_h[i_1x])
        self.assertGreater(f_u[i_rms], 2.0 * f_h[i_rms])

    def test_misalignment_elevates_2x_and_3x_ratios(self) -> None:
        _, s_unbal, _ = generate_signal("unbalance", rpm=1800.0, seed=202)
        _, s_mis, _ = generate_signal("misalignment", rpm=1800.0, seed=202)
        f_u = extract_features(s_unbal, fs=12000.0, rpm=1800.0)
        f_m = extract_features(s_mis, fs=12000.0, rpm=1800.0)
        i_2x = FEATURE_NAMES.index("energy_2x_ratio")
        i_3x = FEATURE_NAMES.index("energy_3x_ratio")
        self.assertGreater(f_m[i_2x] + f_m[i_3x], 3.0 * (f_u[i_2x] + f_u[i_3x]))

    def test_bearing_outer_race_elevates_bpfo_envelope_and_hf_resonance(self) -> None:
        _, s_healthy, _ = generate_signal("healthy", rpm=1800.0, seed=303)
        _, s_bearing, _ = generate_signal("bearing_outer_race", rpm=1800.0, seed=303)
        f_h = extract_features(s_healthy, fs=12000.0, rpm=1800.0)
        f_b = extract_features(s_bearing, fs=12000.0, rpm=1800.0)
        i_bpfo = FEATURE_NAMES.index("env_bpfo_peak_ratio")
        i_hf = FEATURE_NAMES.index("hf_resonance_energy_ratio")
        self.assertGreater(f_b[i_bpfo], 2.5 * f_h[i_bpfo])
        self.assertGreater(f_b[i_hf], 3.0 * f_h[i_hf])

    def test_mechanical_looseness_elevates_subharmonics(self) -> None:
        _, s_unbal, _ = generate_signal("unbalance", rpm=1800.0, seed=404)
        _, s_loose, _ = generate_signal("mechanical_looseness", rpm=1800.0, seed=404)
        f_u = extract_features(s_unbal, fs=12000.0, rpm=1800.0)
        f_l = extract_features(s_loose, fs=12000.0, rpm=1800.0)
        i_sub = FEATURE_NAMES.index("subharmonic_energy_ratio")
        self.assertGreater(f_l[i_sub], 3.0 * f_u[i_sub])

    def test_extract_feature_matrix_shape_and_validation(self) -> None:
        signals, _, meta = generate_dataset(samples_per_class=3, duration=0.25, seed=55)
        X = extract_feature_matrix(signals, meta, fs=12000.0)
        self.assertEqual(X.shape, (3 * len(FAULT_CLASSES), len(FEATURE_NAMES)))
        self.assertEqual(X.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(X)))

        with self.assertRaises(ValueError):
            extract_feature_matrix(signals[:2], meta[:3], fs=12000.0)


if __name__ == "__main__":
    unittest.main()
