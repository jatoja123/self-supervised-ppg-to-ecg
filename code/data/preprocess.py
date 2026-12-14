"""Shared preprocessing: one synchronized chunk -> normalized training windows.

Identical for every dataset:
  resample to the target rate -> band-pass (ECG FIR 0.5-45 Hz, PPG Butterworth
  0.5-8 Hz) -> windows with overlap -> drop flat windows -> min-max to [-1, 1]
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from data.sources.base import Chunk
from signal_preprocessing import (butter_bandpass_ppg, fir_bandpass_ecg,
                                  resample_signal_cubic, segment_with_overlap)

# filtfilt with the 401-tap ECG FIR pads 3 * 400 samples on each side.
MIN_FILTER_SAMPLES = 1204


def window_size(sampling_rate: int, window_seconds: float) -> int:
    return int(round(window_seconds * sampling_rate))


def check_params(sampling_rate: int, window_seconds: float, overlap: float) -> None:
    # The ECG band-pass reaches 45 Hz, so the Nyquist frequency must exceed it.
    if sampling_rate <= 90:
        raise ValueError("sampling_rate must be > 90 Hz (ECG band-pass up to 45 Hz)")
    if not np.isfinite(window_seconds) or window_size(sampling_rate, window_seconds) < 16:
        raise ValueError("Window must contain at least 16 samples")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must satisfy 0 <= overlap < 1")


def _normalize(windows: np.ndarray) -> np.ndarray:
    low = windows.min(axis=1, keepdims=True)
    return (2 * (windows - low) / np.ptp(windows, axis=1, keepdims=True) - 1).astype(np.float32)


def chunk_to_windows(chunk: Chunk, sampling_rate: int, window_seconds: float,
                     overlap: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ppg_windows, ecg_windows), float32 arrays of shape (N, T)."""
    n = window_size(sampling_rate, window_seconds)
    ecg, ppg = chunk.ecg, chunk.ppg
    if chunk.fs != sampling_rate:
        ecg = resample_signal_cubic(ecg, chunk.fs, sampling_rate)
        ppg = resample_signal_cubic(ppg, chunk.fs, sampling_rate)
    if len(ecg) < max(n, MIN_FILTER_SAMPLES):
        empty = np.empty((0, n), dtype=np.float32)
        return empty, empty
    ecg_windows = segment_with_overlap(fir_bandpass_ecg(ecg, sampling_rate), n, overlap)
    ppg_windows = segment_with_overlap(butter_bandpass_ppg(ppg, sampling_rate), n, overlap)
    usable = (np.ptp(ecg_windows, axis=1) > 1e-8) & (np.ptp(ppg_windows, axis=1) > 1e-8)
    return _normalize(ppg_windows[usable]), _normalize(ecg_windows[usable])
