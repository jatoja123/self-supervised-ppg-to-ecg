"""Shared signal preprocessing utilities for dataset loaders."""

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline


def resample_signal_cubic(
    x: np.ndarray, original_fs: float, target_fs: float, *,
    sample_times: np.ndarray | None = None, target_times: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate a signal with a cubic spline, optionally on explicit clocks."""
    if sample_times is None and target_times is None and original_fs == target_fs:
        return x.copy()
    t_old = np.arange(len(x)) / original_fs if sample_times is None else np.asarray(sample_times)
    if target_times is None:
        duration = (len(x) - 1) / original_fs
        # floor (not round): a grid point past the last sample would be NaN.
        n_new = int(np.floor(duration * target_fs + 1e-9)) + 1
        t_new = np.minimum(np.arange(n_new) / target_fs, t_old[-1])
    else:
        t_new = np.asarray(target_times)
    return CubicSpline(t_old, x, extrapolate=False)(t_new)


def fir_bandpass_ecg(x: np.ndarray, fs: int, low: float = 0.5, high: float = 45.0, numtaps: int = 401):
    nyq = fs / 2.0
    taps = signal.firwin(numtaps, [low / nyq, high / nyq], pass_zero=False)
    return signal.filtfilt(taps, [1.0], x)


def butter_bandpass_ppg(x: np.ndarray, fs: int, low: float = 0.5, high: float = 8.0, order: int = 4):
    nyq = fs / 2.0
    b, a = signal.butter(order, [low / nyq, high / nyq], btype="band")
    return signal.filtfilt(b, a, x)


def segment_with_overlap(x: np.ndarray, window_size: int, overlap_ratio: float = 0.2):
    step = max(1, int(window_size * (1.0 - overlap_ratio)))
    segments = []
    for start in range(0, len(x) - window_size + 1, step):
        segments.append(x[start:start + window_size])
    return np.stack(segments, axis=0) if segments else np.empty((0, window_size))
