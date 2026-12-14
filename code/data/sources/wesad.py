"""Adapter for WESAD (RespiBAN chest ECG 700 Hz + Empatica E4 wrist BVP 64 Hz).

Layout: <root>/SX/SX.pkl  (S2..S17; other files of the release are not needed)

SX.pkl holds both devices already cut to a common start, but they were aligned
only once: the PPG delay after the R peak then wanders by up to ~30 ms/min,
in both directions, by more than one RR interval over a session. And the
wrist PPG is often unusable (motion; ~2% clean windows during the TSST).
This adapter therefore:
  1. reads the pickle with an unpickler that admits only numpy arrays,
  2. detects ECG R peaks and PPG systolic peaks,
  3. tracks the slowly varying PPG delay with cross-correlation in short
     segments, following it continuously from the cleanest segment,
  4. matches each PPG peak to the R peak at the tracked delay and warps the
     PPG clock through every matched pair, so each systolic peak lands on its
     R peak, as in the Alyx adapter (beat-to-beat transit time is removed),
  5. keeps only PPG with a clear pulse (autocorrelation over 8 s blocks)
     close to matched beats: this drops motion artifacts and the stretches
     where the delay is unknown,
  6. resamples ECG with an anti-aliasing polyphase filter and the warped PPG
     with a cubic spline onto one grid at the target rate.
"""

from __future__ import annotations

import pickle
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
from scipy import ndimage, signal

from data.sources.base import Chunk, Source
from signal_preprocessing import resample_signal_cubic

ECG_FS, PPG_FS = 700, 64
SEGMENT_SECONDS, HOP_SECONDS = 60.0, 15.0
MAX_LAG = 1.6               # s; the delay search range is [0, MAX_LAG]
ANCHOR_CORRELATION = 0.35   # a segment this clean can (re)start the delay track
FOLLOW_CORRELATION = 0.15   # weaker segments may only continue it
MAX_LAG_STEP = 0.08         # s per hop the track may move (measured drift: ~8 ms per 15 s)
MAX_LOST_SECONDS = 120.0    # after this long without a usable segment, re-anchor
BEAT_TOLERANCE = 0.08       # s between a PPG peak's delay and the tracked delay
MAX_BEAT_GAP = 2.0          # s from a kept PPG sample to the nearest matched beat
MIN_MATCHED_BEATS = 20      # fewer matched beats: the subject is skipped
QUALITY_SECONDS, QUALITY_HOP_SECONDS = 8.0, 2.0
QUALITY_AUTOCORRELATION = 0.5  # PPG block with a clear pulse (same test as zbiory_danych.md)


def default_root() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "WESAD"


class _ArraysOnly(pickle.Unpickler):
    """SX.pkl contains only dicts, strings and numpy arrays; refuse anything else."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
               ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"WESAD pickle refers to {module}.{name}; refusing to load it")
        return super().find_class(module, name)


def read_pickle(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """(ECG at 700 Hz, BVP at 64 Hz) from SX.pkl, both starting at the same time."""
    with path.open("rb") as stream:
        data = _ArraysOnly(stream, encoding="latin1").load()
    try:
        ecg = np.asarray(data["signal"]["chest"]["ECG"], dtype=np.float64).reshape(-1)
        bvp = np.asarray(data["signal"]["wrist"]["BVP"], dtype=np.float64).reshape(-1)
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path}: expected signal/chest/ECG and signal/wrist/BVP") from error
    if len(ecg) < 2 or len(bvp) < 2 or not np.isfinite(ecg).all() or not np.isfinite(bvp).all():
        raise ValueError(f"{path}: empty or non-finite ECG / BVP")
    return ecg, bvp


def sessions(root: Path) -> List[str]:
    """'SX' for every subject folder with its SX.pkl."""
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {root}")
    found = sorted(path.parent.name for path in root.glob("S*/S*.pkl")
                   if path.stem == path.parent.name)
    if not found:
        raise FileNotFoundError(f"No SX/SX.pkl files in {root}; extract them from WESAD.zip")
    return found


def r_peak_times(ecg: np.ndarray, fs: float = ECG_FS) -> np.ndarray:
    b, a = signal.butter(2, [8, 30], btype="band", fs=fs)
    envelope = np.abs(signal.filtfilt(b, a, ecg))
    height = 0.4 * np.percentile(envelope, 99.5)
    if height <= 1e-8:
        return np.empty(0)
    peaks, _ = signal.find_peaks(envelope, distance=int(0.3 * fs), height=height)
    return peaks / fs


def _bandpass_ppg(ppg: np.ndarray, fs: float) -> np.ndarray:
    b, a = signal.butter(4, [0.5, 8], btype="band", fs=fs)
    return signal.filtfilt(b, a, ppg)


def ppg_peak_times(filtered: np.ndarray, fs: float = PPG_FS) -> np.ndarray:
    """Systolic peaks with a prominence threshold that follows the local amplitude."""
    local = ndimage.median_filter(np.abs(filtered), size=int(5 * fs) | 1, mode="nearest")
    peaks, _ = signal.find_peaks(filtered, distance=int(0.3 * fs), prominence=np.maximum(local, 1e-9))
    peaks = peaks[(peaks > 0) & (peaks < len(filtered) - 1)]
    y0, y1, y2 = filtered[peaks - 1], filtered[peaks], filtered[peaks + 1]
    curvature = y0 - 2 * y1 + y2
    offset = np.where(curvature < 0, 0.5 * (y0 - y2) / np.where(curvature < 0, curvature, -1), 0)
    return (peaks + offset) / fs


def _segment_candidates(r_times: np.ndarray, filtered: np.ndarray, fs: float):
    """Per segment: center time and candidate delays with their correlations."""
    n = len(filtered)
    train = np.zeros(n)
    index = np.round(r_times * fs).astype(int)
    train[index[(index >= 0) & (index < n)]] = 1.0
    b, a = signal.butter(4, [0.5, 8], btype="band", fs=fs)
    train = signal.filtfilt(b, a, np.convolve(train, np.hanning(9), mode="same"))
    lags = np.arange(int(MAX_LAG * fs) + 1)
    length, hop = int(SEGMENT_SECONDS * fs), int(HOP_SECONDS * fs)
    result = []
    for start in range(0, max(1, n - length + 1), hop):
        x = filtered[start:start + length]
        y = train[start:start + length]
        scale = np.median(np.abs(x))
        if scale <= 1e-12 or len(x) <= lags[-1] + 1:
            continue
        x = np.clip(x / scale, -6, 6)   # keep motion spikes from dominating
        xc = np.array([np.dot(y[:len(y) - k], x[k:]) for k in lags])
        xc /= np.linalg.norm(y) * np.linalg.norm(x) + 1e-12
        peaks, _ = signal.find_peaks(xc, height=FOLLOW_CORRELATION)
        result.append(((start + len(x) / 2) / fs, lags[peaks] / fs, xc[peaks]))
    return result


def track_delay(r_times: np.ndarray, filtered: np.ndarray,
                fs: float = PPG_FS) -> Tuple[np.ndarray, np.ndarray]:
    """(segment centers, tracked delay or NaN) for one recording.

    The track starts at the most clearly correlated segment and moves to
    neighbours, each time taking the candidate delay closest to the current
    one. It re-anchors on a clean segment after MAX_LOST_SECONDS without
    a usable candidate; segments it cannot follow get NaN.
    """
    segments = _segment_candidates(r_times, filtered, fs)
    centers = np.array([s[0] for s in segments])
    delays = np.full(len(segments), np.nan)
    best = np.array([s[2].max() if len(s[2]) else 0.0 for s in segments])
    done = np.zeros(len(segments), dtype=bool)
    max_lost = int(np.ceil(MAX_LOST_SECONDS / HOP_SECONDS))
    while True:
        open_anchors = np.flatnonzero(~done & (best >= ANCHOR_CORRELATION))
        if not len(open_anchors):
            break
        anchor = open_anchors[np.argmax(best[open_anchors])]
        lags, scores = segments[anchor][1], segments[anchor][2]
        delays[anchor], done[anchor] = lags[np.argmax(scores)], True
        for step in (1, -1):
            current, lost, i = delays[anchor], 0, anchor + step
            while 0 <= i < len(segments) and not done[i] and lost <= max_lost:
                lags = segments[i][1]
                if len(lags):
                    nearest = lags[np.argmin(np.abs(lags - current))]
                    if abs(nearest - current) <= MAX_LAG_STEP * (lost + 1):
                        current, lost = nearest, 0
                        delays[i] = current
                        done[i] = True
                        i += step
                        continue
                lost += 1
                i += step
            # Segments left behind after losing the track stay open for a new anchor.
    return centers, delays


def match_beats(r_times: np.ndarray, ppg_times: np.ndarray, centers: np.ndarray,
                delays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pairs (PPG peak time, R peak time) consistent with the tracked delay."""
    known = np.isfinite(delays)
    if known.sum() == 0 or not len(r_times):
        return np.empty(0), np.empty(0)
    expected = np.interp(ppg_times, centers[known], delays[known])
    # Do not extrapolate the track: only beats within half a segment of a tracked one.
    distance = np.min(np.abs(ppg_times[:, None] - centers[known][None, :]), axis=1)
    pairs_ppg, pairs_r, last_r = [], [], -np.inf
    for peak, delay, far in zip(ppg_times, expected, distance > SEGMENT_SECONDS / 2):
        if far:
            continue
        index = np.searchsorted(r_times, peak - delay)
        candidates = [i for i in (index - 1, index) if 0 <= i < len(r_times)]
        if not candidates:
            continue
        r = r_times[min(candidates, key=lambda i: abs(peak - r_times[i] - delay))]
        if abs(peak - r - delay) <= BEAT_TOLERANCE and r > last_r:
            pairs_ppg.append(peak)
            pairs_r.append(r)
            last_r = r
    return np.asarray(pairs_ppg), np.asarray(pairs_r)


def _resample_ecg(ecg: np.ndarray, fs: int) -> np.ndarray:
    ratio = Fraction(int(fs), ECG_FS)
    return signal.resample_poly(ecg, ratio.numerator, ratio.denominator)


def periodic_mask(filtered: np.ndarray, fs: float = PPG_FS) -> np.ndarray:
    """True on samples covered by a QUALITY_SECONDS block with a clear pulse.

    A block is clear when the normalized autocorrelation of the band-passed
    PPG exceeds QUALITY_AUTOCORRELATION at some lag within 0.33-1.5 s.
    """
    length, hop = int(QUALITY_SECONDS * fs), int(QUALITY_HOP_SECONDS * fs)
    lo, hi = int(0.33 * fs), int(1.5 * fs)
    good = np.zeros(len(filtered), dtype=bool)
    for start in range(0, len(filtered) - length + 1, hop):
        x = filtered[start:start + length] - filtered[start:start + length].mean()
        energy = np.dot(x, x)
        if energy <= 1e-12:
            continue
        ac = np.array([np.dot(x[:len(x) - k], x[k:]) for k in range(lo, hi)]) / energy
        if ac.max() > QUALITY_AUTOCORRELATION:
            good[start:start + length] = True
    return good


def subject_chunks(ecg: np.ndarray, bvp: np.ndarray, subject: str, fs: int,
                   ecg_fs: float = ECG_FS, ppg_fs: float = PPG_FS) -> Iterator[Chunk]:
    r_times = r_peak_times(ecg, ecg_fs)
    filtered = _bandpass_ppg(bvp, ppg_fs)
    centers, delays = track_delay(r_times, filtered, ppg_fs)
    pairs_ppg, pairs_r = match_beats(r_times, ppg_peak_times(filtered, ppg_fs), centers, delays)
    if len(pairs_r) < MIN_MATCHED_BEATS:
        warnings.warn(f"{subject}: only {len(pairs_r)} PPG beats matched to ECG R peaks; skipped")
        return
    ppg_time = np.arange(len(bvp)) / ppg_fs
    nearest = np.abs(ppg_time - pairs_ppg[np.clip(np.searchsorted(pairs_ppg, ppg_time), 0,
                                                  len(pairs_ppg) - 1)])
    previous = np.abs(ppg_time - pairs_ppg[np.clip(np.searchsorted(pairs_ppg, ppg_time) - 1, 0,
                                                   len(pairs_ppg) - 1)])
    near_beat = np.minimum(nearest, previous) <= MAX_BEAT_GAP
    valid = near_beat & periodic_mask(filtered, ppg_fs)
    # Piecewise-linear warp through the matched (PPG peak -> R peak) pairs,
    # as in the Alyx adapter. Both sequences increase strictly (match_beats
    # keeps R peaks in order), so the warped clock increases too. Outside the
    # first/last pair the edge delay is kept.
    warped = np.interp(ppg_time, pairs_ppg, pairs_r)
    before, after = ppg_time < pairs_ppg[0], ppg_time > pairs_ppg[-1]
    warped[before] = ppg_time[before] - (pairs_ppg[0] - pairs_r[0])
    warped[after] = ppg_time[after] - (pairs_ppg[-1] - pairs_r[-1])
    ecg_grid = _resample_ecg(ecg, fs) if ecg_fs == ECG_FS else resample_signal_cubic(ecg, ecg_fs, fs)
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if right - left < 4:
            continue
        times = warped[left:right]
        first = max(int(np.ceil(times[0] * fs)), 0)
        last = min(int(np.floor(times[-1] * fs)), len(ecg_grid) - 1)
        if last - first < 2:
            continue
        grid = np.arange(first, last + 1) / fs
        ppg = resample_signal_cubic(bvp[left:right], ppg_fs, fs, sample_times=times, target_times=grid)
        yield Chunk(subject, subject, ecg_grid[first:last + 1].copy(), ppg, fs)


def iter_chunks(root: Path, fs: int) -> Iterator[Chunk]:
    for name in sessions(root):
        ecg, bvp = read_pickle(root / name / f"{name}.pkl")
        yield from subject_chunks(ecg, bvp, name, fs)


SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
