"""vktime: Pure-Vulkan GPU Time-Series Database, Rolling Windows, Spectral Analysis & Forecasting."""

from .datasets import load_sunspots
from .features import (
    ewma,
    fourier_features,
    make_lag_matrix,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    sliding_windows,
    temporal_split,
)
from .series import TimeSeries, read_csv
from .spectral import (
    autocorrelation,
    detect_anomalies,
    fft,
    fft_uses_subgroup_rotate,
    ifft,
    periodogram,
    phase_fold,
    rfft,
    seasonal_decompose,
)

__all__ = [
    "TimeSeries",
    "autocorrelation",
    "detect_anomalies",
    "ewma",
    "fft",
    "fft_uses_subgroup_rotate",
    "fourier_features",
    "ifft",
    "load_sunspots",
    "make_lag_matrix",
    "periodogram",
    "phase_fold",
    "read_csv",
    "rfft",
    "rolling_max",
    "rolling_mean",
    "rolling_min",
    "rolling_std",
    "seasonal_decompose",
    "sliding_windows",
    "temporal_split",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
