"""Edge-DSP Predictive Maintenance package for rotating machinery diagnostics."""

from .simulator import (
    BearingGeometry,
    FAULT_CLASSES,
    SKF_6205,
    generate_dataset,
    generate_signal,
)
from .filters import (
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
from .features import (
    FEATURE_NAMES,
    extract_feature_matrix,
    extract_features,
)

__all__ = [
    "BearingGeometry",
    "FAULT_CLASSES",
    "SKF_6205",
    "generate_dataset",
    "generate_signal",
    "apply_fir_filter",
    "apply_sos_filter",
    "compute_bode_and_pz",
    "compute_envelope",
    "design_bandpass_butterworth",
    "design_fir_bandpass",
    "design_notch_filter",
    "measure_notch_attenuation_db",
    "measure_snr_db",
    "preprocess_signal",
    "FEATURE_NAMES",
    "extract_feature_matrix",
    "extract_features",
]
