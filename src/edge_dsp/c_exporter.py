"""Zero-allocation C99 code generator and GCC parity verifier for Edge-DSP models.

Exports a fitted StandardScaler, EdgeMLPClassifier, and MahalanobisAnomalyDetector
into a self-contained C99 header (`edge_dsp_model.h`) suitable for bare-metal
microcontrollers (static const float weights in Flash, zero dynamic allocation)
plus a standalone C99 verification harness (`verify_parity.c`).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from .model import EdgeMLPClassifier, MahalanobisAnomalyDetector, StandardScaler


def _fmt_c_float(val: float) -> str:
    """Format a scalar as an exact-roundtrip C99 float32 literal."""
    fval = float(np.float32(val))
    if not np.isfinite(fval):
        raise ValueError(f"Non-finite model weight cannot be exported to C99: {val}")
    if fval == 0.0:
        return "0.0f"
    s = f"{fval:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f"


def _format_1d_array(arr: np.ndarray, indent: str = "    ", per_line: int = 6) -> str:
    """Format a 1D array as a C99 initializer list."""
    vals = [_fmt_c_float(v) for v in np.asarray(arr, dtype=np.float64).ravel()]
    lines = []
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(vals[i : i + per_line])
        suffix = "," if i + per_line < len(vals) else ""
        lines.append(f"{indent}{chunk}{suffix}")
    return "\n".join(lines)


def _format_2d_array(arr: np.ndarray, indent: str = "    ") -> str:
    """Format a 2D array as a nested C99 initializer list."""
    mat = np.asarray(arr, dtype=np.float64)
    rows = []
    for r_idx in range(mat.shape[0]):
        row_vals = ", ".join(_fmt_c_float(v) for v in mat[r_idx])
        comma = "," if r_idx + 1 < mat.shape[0] else ""
        rows.append(f"{indent}{{ {row_vals} }}{comma}")
    return "\n".join(rows)


def _escape_c_string(text: str) -> str:
    """Escape a Python string for safe embedding in a C string literal."""
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def compute_memory_footprint(
    scaler: StandardScaler,
    mlp: EdgeMLPClassifier,
    anomaly_detector: MahalanobisAnomalyDetector,
) -> dict[str, int]:
    """Compute Flash (.rodata) and peak stack RAM (bytes) for float32 C99 inference."""
    if scaler.mean_ is None or scaler.std_ is None:
        raise RuntimeError("StandardScaler must be fitted before computing footprint.")
    if anomaly_detector.mean_ is None or anomaly_detector.inv_cov_ is None:
        raise RuntimeError(
            "MahalanobisAnomalyDetector must be fitted before computing footprint."
        )

    f_dim = int(mlp.input_dim)
    h_dim = int(mlp.hidden_dim)
    c_dim = int(mlp.num_classes)
    bytes_per_float = 4

    scaler_floats = 2 * f_dim  # mean, std
    mlp_floats = f_dim * h_dim + h_dim + h_dim * c_dim + c_dim  # W1, b1, W2, b2
    mahal_floats = f_dim + f_dim * f_dim + 1  # mean, inv_cov, threshold

    flash_bytes = (scaler_floats + mlp_floats + mahal_floats) * bytes_per_float
    # Peak stack buffers in edge_dsp_predict: x_norm[F], hidden[H], logits[C], diff[F], out_probs[C]
    ram_bytes = (2 * f_dim + h_dim + 2 * c_dim) * bytes_per_float

    return {
        "flash_bytes": int(flash_bytes),
        "ram_bytes": int(ram_bytes),
        "num_parameters": int(scaler_floats + mlp_floats + mahal_floats),
    }


def export_to_c99_header(
    scaler: StandardScaler,
    mlp: EdgeMLPClassifier,
    anomaly_detector: MahalanobisAnomalyDetector,
    feature_names: list[str],
    class_names: list[str],
    header_path: str | Path,
) -> Path:
    """Write the self-contained C99 inference header (`edge_dsp_model.h`)."""
    if scaler.mean_ is None or scaler.std_ is None:
        raise RuntimeError("StandardScaler must be fitted before export.")
    if (
        anomaly_detector.mean_ is None
        or anomaly_detector.inv_cov_ is None
        or anomaly_detector.threshold_ is None
    ):
        raise RuntimeError("MahalanobisAnomalyDetector must be fitted before export.")

    f_dim = int(mlp.input_dim)
    h_dim = int(mlp.hidden_dim)
    c_dim = int(mlp.num_classes)

    if len(feature_names) != f_dim:
        raise ValueError(
            f"Expected {f_dim} feature_names, got {len(feature_names)}."
        )
    if len(class_names) != c_dim:
        raise ValueError(
            f"Expected {c_dim} class_names, got {len(class_names)}."
        )

    footprint = compute_memory_footprint(scaler, mlp, anomaly_detector)

    feature_comment = "\n".join(
        f" *   [{idx:2d}] {name}" for idx, name in enumerate(feature_names)
    )
    class_cases = "\n".join(
        f'        case {idx}: return "{_escape_c_string(name)}";'
        for idx, name in enumerate(class_names)
    )

    header_code = f"""/*
 * Auto-generated Edge-DSP Predictive Maintenance C99 Inference Header
 *
 * Architecture: StandardScaler -> Dense({f_dim}->{h_dim}, ReLU) -> Dense({h_dim}->{c_dim}, Softmax)
 *               + Regularized Mahalanobis OOD Anomaly Detector
 * Memory Footprint: Flash = {footprint["flash_bytes"]} bytes, Peak Stack RAM = {footprint["ram_bytes"]} bytes
 * Dynamic Allocation: None (zero malloc/calloc/free)
 *
 * Input Feature Ordering ({f_dim} features):
{feature_comment}
 */

#ifndef EDGE_DSP_MODEL_H
#define EDGE_DSP_MODEL_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>

#define EDGE_DSP_NUM_FEATURES ({f_dim})
#define EDGE_DSP_HIDDEN_DIM ({h_dim})
#define EDGE_DSP_NUM_CLASSES ({c_dim})
#define EDGE_DSP_ANOMALY_THRESHOLD ({_fmt_c_float(anomaly_detector.threshold_)})

static const float EDGE_DSP_SCALER_MEAN[EDGE_DSP_NUM_FEATURES] = {{
{_format_1d_array(scaler.mean_)}
}};

static const float EDGE_DSP_SCALER_STD[EDGE_DSP_NUM_FEATURES] = {{
{_format_1d_array(scaler.std_)}
}};

static const float EDGE_DSP_W1[EDGE_DSP_NUM_FEATURES][EDGE_DSP_HIDDEN_DIM] = {{
{_format_2d_array(mlp.W1)}
}};

static const float EDGE_DSP_B1[EDGE_DSP_HIDDEN_DIM] = {{
{_format_1d_array(mlp.b1)}
}};

static const float EDGE_DSP_W2[EDGE_DSP_HIDDEN_DIM][EDGE_DSP_NUM_CLASSES] = {{
{_format_2d_array(mlp.W2)}
}};

static const float EDGE_DSP_B2[EDGE_DSP_NUM_CLASSES] = {{
{_format_1d_array(mlp.b2)}
}};

static const float EDGE_DSP_MAHAL_MEAN[EDGE_DSP_NUM_FEATURES] = {{
{_format_1d_array(anomaly_detector.mean_)}
}};

static const float EDGE_DSP_MAHAL_INV_COV[EDGE_DSP_NUM_FEATURES][EDGE_DSP_NUM_FEATURES] = {{
{_format_2d_array(anomaly_detector.inv_cov_)}
}};

static inline const char *edge_dsp_class_name(int class_idx) {{
    switch (class_idx) {{
{class_cases}
        default: return "UNKNOWN";
    }}
}}

static inline bool edge_dsp_is_anomaly(float score) {{
    return score > EDGE_DSP_ANOMALY_THRESHOLD;
}}

/*
 * Run end-to-end inference on a single raw feature vector.
 *
 * Parameters:
 *   raw_features      - Pointer to EDGE_DSP_NUM_FEATURES raw (unscaled) floats.
 *   out_probs         - Optional pointer to EDGE_DSP_NUM_CLASSES floats (may be NULL).
 *   out_anomaly_score - Optional pointer to receive Mahalanobis distance (may be NULL).
 *
 * Returns:
 *   Predicted class index in [0, EDGE_DSP_NUM_CLASSES - 1].
 */
static inline int edge_dsp_predict(
    const float *raw_features,
    float *out_probs,
    float *out_anomaly_score
) {{
    float x_norm[EDGE_DSP_NUM_FEATURES];
    float hidden[EDGE_DSP_HIDDEN_DIM];
    float logits[EDGE_DSP_NUM_CLASSES];

    /* 1. Z-score feature standardization */
    for (int i = 0; i < EDGE_DSP_NUM_FEATURES; ++i) {{
        x_norm[i] = (raw_features[i] - EDGE_DSP_SCALER_MEAN[i]) / EDGE_DSP_SCALER_STD[i];
    }}

    /* 2. Hidden layer: Dense + ReLU */
    for (int j = 0; j < EDGE_DSP_HIDDEN_DIM; ++j) {{
        float acc = EDGE_DSP_B1[j];
        for (int i = 0; i < EDGE_DSP_NUM_FEATURES; ++i) {{
            acc += x_norm[i] * EDGE_DSP_W1[i][j];
        }}
        hidden[j] = (acc > 0.0f) ? acc : 0.0f;
    }}

    /* 3. Output layer: Dense */
    float max_logit = -3.402823466e+38f;
    for (int k = 0; k < EDGE_DSP_NUM_CLASSES; ++k) {{
        float acc = EDGE_DSP_B2[k];
        for (int j = 0; j < EDGE_DSP_HIDDEN_DIM; ++j) {{
            acc += hidden[j] * EDGE_DSP_W2[j][k];
        }}
        logits[k] = acc;
        if (acc > max_logit) {{
            max_logit = acc;
        }}
    }}

    /* 4. Numerically stable Softmax & argmax */
    float probs[EDGE_DSP_NUM_CLASSES];
    float sum_exp = 0.0f;
    for (int k = 0; k < EDGE_DSP_NUM_CLASSES; ++k) {{
        probs[k] = expf(logits[k] - max_logit);
        sum_exp += probs[k];
    }}

    int best_class = 0;
    float best_prob = -1.0f;
    for (int k = 0; k < EDGE_DSP_NUM_CLASSES; ++k) {{
        float p = probs[k] / sum_exp;
        if (out_probs != NULL) {{
            out_probs[k] = p;
        }}
        if (p > best_prob) {{
            best_prob = p;
            best_class = k;
        }}
    }}

    /* 5. Mahalanobis OOD anomaly distance in standardized feature space */
    if (out_anomaly_score != NULL) {{
        float diff[EDGE_DSP_NUM_FEATURES];
        for (int i = 0; i < EDGE_DSP_NUM_FEATURES; ++i) {{
            diff[i] = x_norm[i] - EDGE_DSP_MAHAL_MEAN[i];
        }}
        float quad = 0.0f;
        for (int i = 0; i < EDGE_DSP_NUM_FEATURES; ++i) {{
            float row_dot = 0.0f;
            for (int j = 0; j < EDGE_DSP_NUM_FEATURES; ++j) {{
                row_dot += EDGE_DSP_MAHAL_INV_COV[i][j] * diff[j];
            }}
            quad += diff[i] * row_dot;
        }}
        *out_anomaly_score = (quad > 0.0f) ? sqrtf(quad) : 0.0f;
    }}

    return best_class;
}}

#endif /* EDGE_DSP_MODEL_H */
"""

    target = Path(header_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(header_code, encoding="utf-8")
    return target


def export_parity_harness(
    harness_path: str | Path,
    header_filename: str = "edge_dsp_model.h",
) -> Path:
    """Write the standalone C99 verification harness (`verify_parity.c`)."""
    harness_code = f"""/*
 * Standalone C99 Parity Verification Harness for Edge-DSP Model
 *
 * Reads CSV/whitespace-separated raw feature rows from stdin (or from a file
 * path passed as argv[1]) and prints for each row:
 *   <predicted_class>,<prob_0>,...,<prob_C-1>,<anomaly_score>,<is_anomaly>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "{header_filename}"

static int parse_feature_row(const char *line, float *out_features, int expected_count) {{
    const char *ptr = line;
    int count = 0;

    while (count < expected_count) {{
        while (*ptr == ' ' || *ptr == '\\t' || *ptr == ',' || *ptr == '\\r' || *ptr == '\\n') {{
            ++ptr;
        }}
        if (*ptr == '\\0') {{
            break;
        }}
        char *endptr = NULL;
        float val = strtof(ptr, &endptr);
        if (endptr == ptr) {{
            return -1;
        }}
        out_features[count++] = val;
        ptr = endptr;
    }}
    return count;
}}

int main(int argc, char **argv) {{
    FILE *fp = stdin;
    if (argc > 1) {{
        fp = fopen(argv[1], "r");
        if (fp == NULL) {{
            fprintf(stderr, "Failed to open input file: %s\\n", argv[1]);
            return 1;
        }}
    }}

    char line[8192];
    float features[EDGE_DSP_NUM_FEATURES];
    float probs[EDGE_DSP_NUM_CLASSES];

    while (fgets(line, (int)sizeof(line), fp) != NULL) {{
        int n_parsed = parse_feature_row(line, features, EDGE_DSP_NUM_FEATURES);
        if (n_parsed == 0) {{
            continue;
        }}
        if (n_parsed != EDGE_DSP_NUM_FEATURES) {{
            fprintf(
                stderr,
                "Expected %d features per row, parsed %d\\n",
                EDGE_DSP_NUM_FEATURES,
                n_parsed
            );
            if (fp != stdin) {{
                fclose(fp);
            }}
            return 2;
        }}

        float anomaly_score = 0.0f;
        int pred_class = edge_dsp_predict(features, probs, &anomaly_score);
        int is_anom = edge_dsp_is_anomaly(anomaly_score) ? 1 : 0;

        printf("%d", pred_class);
        for (int k = 0; k < EDGE_DSP_NUM_CLASSES; ++k) {{
            printf(",%.9g", (double)probs[k]);
        }}
        printf(",%.9g,%d\\n", (double)anomaly_score, is_anom);
    }}

    if (fp != stdin) {{
        fclose(fp);
    }}
    return 0;
}}
"""

    target = Path(harness_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(harness_code, encoding="utf-8")
    return target


def export_to_c99(
    scaler: StandardScaler,
    mlp: EdgeMLPClassifier,
    anomaly_detector: MahalanobisAnomalyDetector,
    feature_names: list[str],
    class_names: list[str],
    output_dir: str | Path,
) -> dict[str, str | int]:
    """Export the full Edge-DSP model and verification harness to C99 files.

    Writes `<output_dir>/edge_dsp_model.h` and `<output_dir>/verify_parity.c`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    header_path = export_to_c99_header(
        scaler=scaler,
        mlp=mlp,
        anomaly_detector=anomaly_detector,
        feature_names=feature_names,
        class_names=class_names,
        header_path=out_path / "edge_dsp_model.h",
    )
    harness_path = export_parity_harness(
        harness_path=out_path / "verify_parity.c",
        header_filename=header_path.name,
    )
    footprint = compute_memory_footprint(scaler, mlp, anomaly_detector)

    return {
        "header_path": str(header_path),
        "harness_path": str(harness_path),
        "flash_bytes": footprint["flash_bytes"],
        "ram_bytes": footprint["ram_bytes"],
    }


def verify_c99_parity(
    X_test: np.ndarray,
    scaler: StandardScaler,
    mlp: EdgeMLPClassifier,
    anomaly_detector: MahalanobisAnomalyDetector,
    output_dir: str | Path,
) -> dict[str, bool | float | int]:
    """Compile and execute the C99 harness on `X_test` and compare against Python."""
    X_raw = np.asarray(X_test, dtype=np.float64)
    if X_raw.ndim != 2:
        raise ValueError(f"Expected 2D array for X_test, got shape {X_raw.shape}.")

    base_dir = Path(output_dir)
    if (base_dir / "verify_parity.c").exists():
        c_dir = base_dir
    elif (base_dir / "c_export" / "verify_parity.c").exists():
        c_dir = base_dir / "c_export"
    else:
        raise FileNotFoundError(
            f"Could not find verify_parity.c in {base_dir} or {base_dir / 'c_export'}."
        )

    harness_src = c_dir / "verify_parity.c"
    binary_path = c_dir / "verify_parity"

    gcc_bin = shutil.which("gcc")
    if gcc_bin is None:
        return {
            "compiled": False,
            "max_prob_diff": float("nan"),
            "max_anomaly_diff": float("nan"),
            "all_classes_match": False,
            "num_samples": int(X_raw.shape[0]),
        }

    compile_cmd = [
        gcc_bin,
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(harness_src),
        "-o",
        str(binary_path),
        "-lm",
    ]
    compile_res = subprocess.run(
        compile_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if compile_res.returncode != 0:
        return {
            "compiled": False,
            "max_prob_diff": float("nan"),
            "max_anomaly_diff": float("nan"),
            "all_classes_match": False,
            "num_samples": int(X_raw.shape[0]),
        }

    # Prepare CSV stdin payload using exact float32 representations so both sides see identical inputs
    csv_lines = [
        ",".join(f"{float(np.float32(val)):.9g}" for val in row)
        for row in X_raw
    ]
    stdin_payload = "\n".join(csv_lines) + "\n"

    run_res = subprocess.run(
        [str(binary_path)],
        input=stdin_payload,
        capture_output=True,
        text=True,
        check=True,
    )

    out_lines = [ln.strip() for ln in run_res.stdout.splitlines() if ln.strip()]
    num_samples = X_raw.shape[0]
    if len(out_lines) != num_samples:
        raise RuntimeError(
            f"C99 harness returned {len(out_lines)} rows for {num_samples} input samples."
        )

    c_classes = np.zeros(num_samples, dtype=np.int64)
    c_probs = np.zeros((num_samples, mlp.num_classes), dtype=np.float64)
    c_scores = np.zeros(num_samples, dtype=np.float64)

    for idx, ln in enumerate(out_lines):
        parts = ln.split(",")
        c_classes[idx] = int(parts[0])
        c_probs[idx] = [float(p) for p in parts[1 : 1 + mlp.num_classes]]
        c_scores[idx] = float(parts[1 + mlp.num_classes])

    # Python reference inference
    X_scaled = scaler.transform(X_raw)
    py_probs = mlp.predict_proba(X_scaled)
    py_classes = mlp.predict(X_scaled)
    py_scores = anomaly_detector.score(X_scaled)

    max_prob_diff = float(np.max(np.abs(py_probs - c_probs)))
    max_anomaly_diff = float(np.max(np.abs(py_scores - c_scores)))
    all_classes_match = bool(np.array_equal(py_classes, c_classes))

    return {
        "compiled": True,
        "max_prob_diff": max_prob_diff,
        "max_anomaly_diff": max_anomaly_diff,
        "all_classes_match": all_classes_match,
        "num_samples": int(num_samples),
    }


# Alias matching package __init__.py export
compile_and_run_parity_check = verify_c99_parity
