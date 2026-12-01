"""Unit tests for Edge-DSP ML models, anomaly detection, metrics, and C99 export parity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from edge_dsp.c_exporter import (
    compute_memory_footprint,
    export_to_c99,
    verify_c99_parity,
)
from edge_dsp.model import (
    EdgeMLPClassifier,
    MahalanobisAnomalyDetector,
    StandardScaler,
    classification_metrics,
    compute_accuracy,
    compute_auroc,
    compute_confusion_matrix,
    compute_f1,
)


def _make_synthetic_dataset(
    n_per_class: int = 80,
    n_features: int = 12,
    num_classes: int = 5,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate well-separated 5-class synthetic data plus OOD anomaly samples."""
    rng = np.random.default_rng(seed)

    # Distinct class centroids with varying feature scales (realistic raw DSP features)
    scales = np.linspace(0.5, 50.0, n_features)
    offsets = np.linspace(-20.0, 100.0, n_features)

    centroids = np.zeros((num_classes, n_features), dtype=np.float64)
    for c in range(num_classes):
        direction = np.zeros(n_features, dtype=np.float64)
        direction[c * 2 : c * 2 + 2] = 4.5
        direction[(c + 2) % n_features] = -3.0
        centroids[c] = offsets + direction * scales

    X_list = []
    y_list = []
    for c in range(num_classes):
        noise = rng.normal(0.0, 0.75, size=(n_per_class, n_features)) * scales
        X_list.append(centroids[c] + noise)
        y_list.append(np.full(n_per_class, c, dtype=np.int64))

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)

    # Shuffle deterministically
    perm = rng.permutation(len(y_all))
    X_all = X_all[perm]
    y_all = y_all[perm]

    # Out-of-distribution anomaly samples far from class-0 (Healthy) distribution
    ood_shift = np.full(n_features, 8.0) * scales
    X_ood = centroids[0] + ood_shift + rng.normal(0.0, 1.0, size=(60, n_features)) * scales

    return X_all, y_all, X_ood


class TestStandardScaler(unittest.TestCase):
    """Tests for StandardScaler fit, transform, and zero-variance guard."""

    def test_fit_transform_and_zero_std_guard(self) -> None:
        X = np.array(
            [
                [1.0, 10.0, 5.0],
                [3.0, 20.0, 5.0],
                [5.0, 30.0, 5.0],
            ],
            dtype=np.float64,
        )
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        self.assertIsNotNone(scaler.mean_)
        self.assertIsNotNone(scaler.std_)
        np.testing.assert_allclose(scaler.mean_, [3.0, 20.0, 5.0])
        self.assertAlmostEqual(float(scaler.std_[2]), 1e-8)

        # Non-constant columns should have zero mean and unit std
        np.testing.assert_allclose(np.mean(X_scaled[:, :2], axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.std(X_scaled[:, :2], axis=0), 1.0, atol=1e-12)
        # Constant column transforms cleanly to zeros without NaN/Inf
        np.testing.assert_allclose(X_scaled[:, 2], 0.0, atol=1e-12)
        self.assertTrue(np.all(np.isfinite(X_scaled)))


class TestMetricsHelpers(unittest.TestCase):
    """Tests for pure-NumPy evaluation metrics."""

    def test_confusion_matrix_accuracy_f1_auroc(self) -> None:
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
        self.assertEqual(cm.shape, (3, 3))
        self.assertEqual(int(cm[0, 0]), 1)
        self.assertEqual(int(cm[0, 1]), 1)
        self.assertAlmostEqual(compute_accuracy(y_true, y_pred), 5.0 / 6.0)

        y_bin = np.array([0, 0, 0, 1, 1, 1])
        y_hat = np.array([0, 0, 1, 1, 1, 0])
        self.assertAlmostEqual(compute_f1(y_bin, y_hat), 2.0 / 3.0)

        # Perfect separation -> AUROC == 1.0
        scores_perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        self.assertAlmostEqual(compute_auroc(y_bin, scores_perfect), 1.0)

        # All tied scores -> AUROC == 0.5
        scores_tied = np.ones(6)
        self.assertAlmostEqual(compute_auroc(y_bin, scores_tied), 0.5)

        report = classification_metrics(y_true, y_pred, num_classes=3)
        self.assertAlmostEqual(float(report["accuracy"]), 5.0 / 6.0)
        self.assertGreater(float(report["macro_f1"]), 0.8)


class TestModelAndC99Export(unittest.TestCase):
    """End-to-end tests for EdgeMLPClassifier, MahalanobisAnomalyDetector, and C99 parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.n_features = 12
        cls.num_classes = 5
        cls.X_all, cls.y_all, cls.X_ood = _make_synthetic_dataset(
            n_per_class=90,
            n_features=cls.n_features,
            num_classes=cls.num_classes,
            seed=42,
        )

        # Split into train (60%), val (20%), test (20%)
        n = len(cls.y_all)
        n_train = int(0.6 * n)
        n_val = int(0.2 * n)

        cls.X_train_raw = cls.X_all[:n_train]
        cls.y_train = cls.y_all[:n_train]
        cls.X_val_raw = cls.X_all[n_train : n_train + n_val]
        cls.y_val = cls.y_all[n_train : n_train + n_val]
        cls.X_test_raw = cls.X_all[n_train + n_val :]
        cls.y_test = cls.y_all[n_train + n_val :]

        cls.scaler = StandardScaler()
        cls.X_train = cls.scaler.fit_transform(cls.X_train_raw)
        cls.X_val = cls.scaler.transform(cls.X_val_raw)
        cls.X_test = cls.scaler.transform(cls.X_test_raw)
        cls.X_ood_scaled = cls.scaler.transform(cls.X_ood)

        cls.mlp = EdgeMLPClassifier(
            input_dim=cls.n_features,
            hidden_dim=16,
            num_classes=cls.num_classes,
            lr=0.01,
            l2=1e-3,
            epochs=400,
            seed=42,
        )
        cls.history = cls.mlp.fit(cls.X_train, cls.y_train, cls.X_val, cls.y_val)

        # Fit Mahalanobis detector on Healthy (class 0) training samples
        cls.detector = MahalanobisAnomalyDetector(reg=1e-4)
        cls.detector.fit(cls.X_train[cls.y_train == 0], percentile=99.0)

    def test_edge_mlp_accuracy_and_weights(self) -> None:
        self.assertEqual(self.mlp.W1.shape, (self.n_features, 16))
        self.assertEqual(self.mlp.b1.shape, (16,))
        self.assertEqual(self.mlp.W2.shape, (16, self.num_classes))
        self.assertEqual(self.mlp.b2.shape, (self.num_classes,))

        self.assertEqual(len(self.history["train_loss"]), 400)
        self.assertEqual(len(self.history["val_loss"]), 400)

        probs = self.mlp.predict_proba(self.X_test)
        self.assertEqual(probs.shape, (len(self.y_test), self.num_classes))
        np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)

        y_pred = self.mlp.predict(self.X_test)
        acc = compute_accuracy(self.y_test, y_pred)
        self.assertGreater(acc, 0.95, f"Expected test accuracy > 0.95, got {acc:.4f}")

    def test_mahalanobis_anomaly_detector(self) -> None:
        X_normal_test = self.X_test[self.y_test == 0]
        normal_scores = self.detector.score(X_normal_test)
        ood_scores = self.detector.score(self.X_ood_scaled)

        y_binary = np.concatenate(
            [np.zeros(len(normal_scores), dtype=np.int64), np.ones(len(ood_scores), dtype=np.int64)]
        )
        all_scores = np.concatenate([normal_scores, ood_scores])

        auroc = compute_auroc(y_binary, all_scores)
        self.assertGreater(auroc, 0.95, f"Expected OOD AUROC > 0.95, got {auroc:.4f}")

        ood_flags = self.detector.is_anomaly(self.X_ood_scaled)
        self.assertEqual(ood_flags.dtype, np.dtype(bool))
        self.assertGreater(float(np.mean(ood_flags)), 0.95)

    def test_c99_export_and_gcc_parity(self) -> None:
        feature_names = [f"feat_{i}" for i in range(self.n_features)]
        class_names = ["Healthy", "InnerRace", "OuterRace", "BallFault", "Unbalance"]

        with tempfile.TemporaryDirectory() as tmpdir:
            c_out_dir = Path(tmpdir) / "c_export"
            export_info = export_to_c99(
                scaler=self.scaler,
                mlp=self.mlp,
                anomaly_detector=self.detector,
                feature_names=feature_names,
                class_names=class_names,
                output_dir=c_out_dir,
            )

            header_path = Path(str(export_info["header_path"]))
            harness_path = Path(str(export_info["harness_path"]))
            self.assertTrue(header_path.exists())
            self.assertTrue(harness_path.exists())
            self.assertGreater(int(export_info["flash_bytes"]), 0)
            self.assertGreater(int(export_info["ram_bytes"]), 0)

            footprint = compute_memory_footprint(self.scaler, self.mlp, self.detector)
            self.assertEqual(export_info["flash_bytes"], footprint["flash_bytes"])
            self.assertEqual(export_info["ram_bytes"], footprint["ram_bytes"])

            header_text = header_path.read_text(encoding="utf-8")
            self.assertIn("static const float", header_text)
            self.assertIn("edge_dsp_predict", header_text)
            self.assertIn("edge_dsp_is_anomaly", header_text)
            self.assertNotIn("malloc(", header_text)

            # Verify parity across both in-distribution test set and OOD anomalies
            X_eval = np.vstack([self.X_test_raw, self.X_ood[:20]])
            parity = verify_c99_parity(
                X_test=X_eval,
                scaler=self.scaler,
                mlp=self.mlp,
                anomaly_detector=self.detector,
                output_dir=c_out_dir,
            )

            self.assertTrue(parity["compiled"], "GCC compilation failed.")
            self.assertTrue(parity["all_classes_match"], "C99 vs Python class mismatch.")
            self.assertEqual(parity["num_samples"], len(X_eval))
            self.assertLess(
                float(parity["max_prob_diff"]),
                1e-5,
                f"max_prob_diff too large: {parity['max_prob_diff']}",
            )
            self.assertLess(
                float(parity["max_anomaly_diff"]),
                1e-4,
                f"max_anomaly_diff too large: {parity['max_anomaly_diff']}",
            )


if __name__ == "__main__":
    unittest.main()
