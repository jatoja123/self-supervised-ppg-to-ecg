"""Beat-level PPG -> ECG alignment shared by datasets with a chest ECG and a PPG.

Used where the PPG delay after the R peak is not known in advance or changes
over a recording (WESAD: two devices whose alignment drifts; CapnoBase: one
monitor, physiological delay). The convention is the one of the Alyx adapter:
every PPG systolic peak is moved onto its R peak.

  1. detect ECG R peaks and PPG systolic peaks,
  2. track the PPG delay with cross-correlation in SEGMENT_SECONDS segments
     (hop HOP_SECONDS), following it continuously from the cleanest segment,
     so the track never jumps to the neighbouring beat,
  3. match each PPG peak to the R peak at the tracked delay,
  4. warp the PPG clock through every matched pair (beat-to-beat transit
     time is removed, as in Alyx),
  5. keep only PPG with a clear pulse (autocorrelation over 8 s blocks) close
     to matched beats; cut around ECG dropouts and saturation and around
     PPG dropouts (brief PPG clipping in every beat is kept),
  6. resample ECG with an anti-aliasing polyphase filter and the warped PPG
     with a cubic spline (low-passed first when it is downsampled).
"""

from __future__ import annotations

import warnings
from fractions import Fraction
from typing import Iterator, Tuple

import numpy as np
from scipy import ndimage, signal

from data.sources.base import Chunk
from signal_preprocessing import resample_signal_cubic

SEGMENT_SECONDS, HOP_SECONDS = 60.0, 15.0
MAX_LAG = 1.6               # s; the delay search range is [0, MAX_LAG]
ANCHOR_CORRELATION = 0.35   # a segment this clean can (re)start the delay track
FOLLOW_CORRELATION = 0.15   # weaker segments may only continue it
MAX_LAG_STEP = 0.08         # s per hop the track may move (WESAD drift: ~8 ms per 15 s)
MAX_LOST_SECONDS = 120.0    # after this long without a usable segment, re-anchor
BEAT_TOLERANCE = 0.08       # s between a PPG peak's delay and the tracked delay
MAX_BEAT_GAP = 2.0          # s from a kept PPG sample to the nearest matched beat
MIN_MATCHED_BEATS = 20      # fewer matched beats: the recording is skipped
QUALITY_SECONDS, QUALITY_HOP_SECONDS = 8.0, 2.0
QUALITY_AUTOCORRELATION = 0.5  # PPG block with a clear pulse (same test as zbiory_danych.md)
RAIL_SECONDS = 0.1          # longer run on the signal's min/max value = saturation
FLAT_SECONDS = 0.5          # longer run of identical values anywhere = dropout
FLAT_MARGIN_SECONDS = 1.0   # also discard this much around such a stretch


def r_peak_times(ecg: np.ndarray, fs: float) -> np.ndarray:
    b, a = signal.butter(2, [8, 30], btype="band", fs=fs)
    envelope = np.abs(signal.filtfilt(b, a, ecg))
    height = 0.4 * np.percentile(envelope, 99.5)
    if height <= 1e-8:
        return np.empty(0)
    peaks, _ = signal.find_peaks(envelope, distance=int(0.3 * fs), height=height)
    return peaks / fs


def bandpass_ppg(ppg: np.ndarray, fs: float) -> np.ndarray:
    b, a = signal.butter(4, [0.5, 8], btype="band", fs=fs)
    return signal.filtfilt(b, a, ppg)


def ppg_peak_times(filtered: np.ndarray, fs: float) -> np.ndarray:
    """Systolic peaks with a prominence threshold that follows the local amplitude."""
    local = ndimage.median_filter(np.abs(filtered), size=int(5 * fs) | 1, mode="nearest")
    peaks, _ = signal.find_peaks(filtered, distance=int(0.3 * fs), prominence=np.maximum(local, 1e-9))
    peaks = peaks[(peaks > 0) & (peaks < len(filtered) - 1)]
    y0, y1, y2 = filtered[peaks - 1], filtered[peaks], filtered[peaks + 1]
    curvature = y0 - 2 * y1 + y2
    offset = np.where(curvature < 0, 0.5 * (y0 - y2) / np.where(curvature < 0, curvature, -1), 0)
    return (peaks + offset) / fs


def segment_candidates(r_times: np.ndarray, filtered: np.ndarray, fs: float):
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
                fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """(segment centers, tracked delay or NaN) for one recording.

    The track starts at the most clearly correlated segment and moves to
    neighbours, each time taking the candidate delay closest to the current
    one. It re-anchors on a clean segment after MAX_LOST_SECONDS without
    a usable candidate; segments it cannot follow get NaN.
    """
    segments = segment_candidates(r_times, filtered, fs)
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


def periodic_mask(filtered: np.ndarray, fs: float) -> np.ndarray:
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


def flat_mask(x: np.ndarray, fs: float, rail_seconds: float = RAIL_SECONDS) -> np.ndarray:
    """True in (and near) saturated or dropped-out stretches of x.

    A run of identical values counts when it is longer than FLAT_SECONDS, or
    longer than rail_seconds on the signal's minimum / maximum (saturation).
    """
    same = np.r_[False, np.diff(x) == 0]
    edges = np.diff(np.r_[0, same.astype(np.int8), 0])
    bad = np.zeros(len(x), dtype=bool)
    margin = int(FLAT_MARGIN_SECONDS * fs)
    low, high = x.min(), x.max()
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        start = left - 1            # first sample of the run of identical values
        seconds = (right - start) / fs
        if seconds > FLAT_SECONDS or (x[start] in (low, high) and seconds > rail_seconds):
            bad[max(0, start - margin):right + margin] = True
    return bad


def resample_poly_to(x: np.ndarray, source_fs: float, fs: int) -> np.ndarray:
    """Anti-aliased resampling between integer rates (e.g. 700 or 300 -> 130 Hz)."""
    ratio = Fraction(int(fs), int(source_fs))
    return signal.resample_poly(x, ratio.numerator, ratio.denominator)


def aligned_chunks(ecg: np.ndarray, ppg: np.ndarray, subject, session: str, fs: int,
                   ecg_fs: float, ppg_fs: float) -> Iterator[Chunk]:
    """Chunks at `fs` with every matched PPG systolic peak on its ECG R peak.

    ecg and ppg start at the same time (t = 0) on their own sample clocks.
    """
    r_times = r_peak_times(ecg, ecg_fs)
    filtered = bandpass_ppg(ppg, ppg_fs)
    centers, delays = track_delay(r_times, filtered, ppg_fs)
    pairs_ppg, pairs_r = match_beats(r_times, ppg_peak_times(filtered, ppg_fs), centers, delays)
    if len(pairs_r) < MIN_MATCHED_BEATS:
        warnings.warn(f"{session}: only {len(pairs_r)} PPG beats matched to ECG R peaks; skipped")
        return
    ppg_time = np.arange(len(ppg)) / ppg_fs
    after_index = np.clip(np.searchsorted(pairs_ppg, ppg_time), 0, len(pairs_ppg) - 1)
    before_index = np.clip(after_index - 1, 0, len(pairs_ppg) - 1)
    near_beat = np.minimum(np.abs(ppg_time - pairs_ppg[after_index]),
                           np.abs(ppg_time - pairs_ppg[before_index])) <= MAX_BEAT_GAP
    # PPG clipped at its rails for a moment in every beat (CapnoBase 0009 and
    # 0029: troughs and some tops) keeps its pulse; only dropouts are cut.
    valid = near_beat & periodic_mask(filtered, ppg_fs) & ~flat_mask(ppg, ppg_fs, FLAT_SECONDS)
    # Piecewise-linear warp through the matched (PPG peak -> R peak) pairs,
    # as in the Alyx adapter. Both sequences increase strictly (match_beats
    # keeps R peaks in order), so the warped clock increases too. Outside the
    # first/last pair the edge delay is kept.
    warped = np.interp(ppg_time, pairs_ppg, pairs_r)
    before, after = ppg_time < pairs_ppg[0], ppg_time > pairs_ppg[-1]
    warped[before] = ppg_time[before] - (pairs_ppg[0] - pairs_r[0])
    warped[after] = ppg_time[after] - (pairs_ppg[-1] - pairs_r[-1])
    ecg_grid = resample_poly_to(ecg, ecg_fs, fs)
    ecg_bad = flat_mask(ecg, ecg_fs)
    grid_bad = ecg_bad[np.minimum(np.round(np.arange(len(ecg_grid)) / fs * ecg_fs).astype(int),
                                  len(ecg_bad) - 1)]
    if ppg_fs > fs:   # the cubic spline does not filter: remove what would alias
        b, a = signal.butter(4, 0.45 * fs, btype="low", fs=ppg_fs)
        ppg = signal.filtfilt(b, a, ppg)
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
        aligned = resample_signal_cubic(ppg[left:right], ppg_fs, fs, sample_times=times, target_times=grid)
        good = ~grid_bad[first:last + 1]
        run_edges = np.diff(np.r_[False, good, False].astype(np.int8))
        for a0, a1 in zip(np.flatnonzero(run_edges == 1), np.flatnonzero(run_edges == -1)):
            if a1 - a0 >= 2:
                yield Chunk(subject, session, ecg_grid[first + a0:first + a1].copy(),
                            aligned[a0:a1].copy(), fs)
