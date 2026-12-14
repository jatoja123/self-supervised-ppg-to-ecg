"""Adapter for Who is Alyx? (Polar H10 ECG 130 Hz + Empatica PPG 64 Hz).

Layout: <root>/players/<subject>/<session>/{polar-h10/ECG.json, empatica/PPG.json}

The two devices have separate clocks, so this adapter:
  1. reads both JSON files and rebuilds the sample times,
  2. warps the PPG clock so systolic peaks land on the matching ECG R peaks,
  3. interpolates both signals (cubic spline) onto one uniform grid,
  4. cuts the grid at gaps longer than three native sample periods.
Filtering, windowing and normalization happen later in data.preprocess.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
from scipy import signal

from data.sources.base import Chunk, Source
from signal_preprocessing import butter_bandpass_ppg, resample_signal_cubic

ECG_FS, PPG_FS = 130, 64
ECG_FILE, PPG_FILE = Path("polar-h10") / "ECG.json", Path("empatica") / "PPG.json"


def default_root() -> Path:
    data_root = Path(__file__).resolve().parents[3] / "data"
    unversioned = data_root / "who-is-alyx"
    return unversioned if unversioned.is_dir() else data_root / "who-is-alyx-2.1"


def _players(root: Path) -> Path:
    players = root if root.name == "players" else root / "players"
    if not players.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {players}")
    return players


def sessions(root: Path) -> List[str]:
    """'<subject>/<session>' for every session that has both ECG and PPG."""
    players = _players(root)
    found = sorted(
        f"{ecg.parents[2].name}/{ecg.parents[1].name}"
        for ecg in players.glob(f"*/*/{ECG_FILE.as_posix()}")
        if (ecg.parents[1] / PPG_FILE).is_file()
    )
    if not found:
        raise FileNotFoundError(
            f"No PPG.json / ECG.json pairs in {players}. If only *.dvc files exist, "
            f"retrieve the physiological files with DVC from {root} before training.")
    return found


def read_alyx_signal(path: Path, *, native_sampling_rate: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Read timestamp -> [value] or Alyx index -> [value, receipt time] JSON.

    Indexed Alyx recordings use the native sample clock, anchored at the first
    sample's receipt time. Receipt times describe Bluetooth delivery batches,
    not individual acquisition times. Missing indices remain gaps; sample loss
    without missing indices cannot be recovered from this format.
    Numeric Unix times may use s/ms/us/ns.
    ISO timestamps are also accepted; naive ISO times must share a timezone.
    """
    with path.open(encoding="utf-8") as stream:
        samples = json.load(stream)["data"]
    if not isinstance(samples, dict) or len(samples) < 2:
        raise ValueError(f"{path}: expected at least two timestamped samples")
    try:
        timestamps = np.array([float(key) for key in samples], dtype=np.float64)
    except ValueError:
        timestamps = np.array([
            datetime.fromisoformat(key.replace("Z", "+00:00")).timestamp()
            for key in samples
        ])
    else:
        first_sample = next(iter(samples.values()))
        indexed = (isinstance(first_sample, list) and len(first_sample) >= 2
                   and isinstance(first_sample[1], str)
                   and np.all(timestamps == np.floor(timestamps))
                   and np.all((timestamps >= 0) & (timestamps < 1e11)))
        if indexed:
            if native_sampling_rate is None:
                native_sampling_rate = {"ECG": ECG_FS, "PPG": PPG_FS}.get(path.stem)
            if native_sampling_rate is None or not np.isfinite(native_sampling_rate) or native_sampling_rate <= 0:
                raise ValueError(f"{path}: indexed samples require a positive native_sampling_rate")
            first_index = int(np.argmin(timestamps))
            first_time = list(samples.values())[first_index][1]
            origin = datetime.fromisoformat(first_time.replace("Z", "+00:00")).timestamp()
            timestamps = origin + (timestamps - timestamps[first_index]) / native_sampling_rate
        else:
            magnitude = np.median(np.abs(timestamps))
            divisor = 1e9 if magnitude >= 1e17 else 1e6 if magnitude >= 1e14 else 1e3 if magnitude >= 1e11 else 1
            timestamps /= divisor
    values = np.array([
        value[0] if isinstance(value, list) else value for value in samples.values()
    ], dtype=np.float64)
    if not np.isfinite(timestamps).all() or not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite timestamps or samples")
    order = np.argsort(timestamps, kind="stable")
    timestamps, values = timestamps[order], values[order]
    timestamps, unique_indices = np.unique(timestamps, return_index=True)
    if len(timestamps) < 2:
        raise ValueError(f"{path}: fewer than two distinct timestamps")
    return timestamps, values[unique_indices]


def _beat_peaks(times: np.ndarray, values: np.ndarray, fs: int, *, ppg: bool) -> np.ndarray:
    """Detect beat peaks within uninterrupted native-clock runs."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(times) > 3.0 / fs) + 1, len(times)]
    peaks = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right - left < 2 * fs:
            continue
        x = values[left:right]
        if ppg:
            x = butter_bandpass_ppg(x, fs)
        prominence = 0.3 * np.ptp(x)
        if prominence <= 1e-8:
            continue
        indices, _ = signal.find_peaks(x, distance=int(0.45 * fs), prominence=prominence)
        peaks.extend(times[left + indices])
    return np.asarray(peaks)


def _align_ppg_to_ecg_peaks(ecg_time: np.ndarray, ecg: np.ndarray,
                            ppg_time: np.ndarray, ppg: np.ndarray) -> Optional[np.ndarray]:
    """Warp the PPG clock so matched systolic peaks land on ECG R peaks."""
    r_peaks = _beat_peaks(ecg_time, ecg, ECG_FS, ppg=False)
    systolic_peaks = _beat_peaks(ppg_time, ppg, PPG_FS, ppg=True)
    if not len(r_peaks) or not len(systolic_peaks):
        return None
    matched_ppg, matched_ecg = [], []
    used_r = set()
    for peak in systolic_peaks:
        r_index = np.searchsorted(r_peaks, peak + 0.05, side="right") - 1
        if r_index < 0 or r_index in used_r:
            continue
        delay = peak - r_peaks[r_index]
        if -0.05 <= delay <= 0.5:
            matched_ppg.append(peak)
            matched_ecg.append(r_peaks[r_index])
            used_r.add(r_index)
    if not matched_ppg:
        return None
    source, target = np.asarray(matched_ppg), np.asarray(matched_ecg)
    aligned = np.interp(ppg_time, source, target)
    aligned[ppg_time < source[0]] = ppg_time[ppg_time < source[0]] + target[0] - source[0]
    aligned[ppg_time > source[-1]] = ppg_time[ppg_time > source[-1]] + target[-1] - source[-1]
    return aligned


def _session_chunks(session_dir: Path, name: str, subject, fs: int) -> Iterator[Chunk]:
    ecg_time, ecg = read_alyx_signal(session_dir / ECG_FILE, native_sampling_rate=ECG_FS)
    ppg_time, ppg = read_alyx_signal(session_dir / PPG_FILE, native_sampling_rate=PPG_FS)
    # A PPG systolic peak follows the corresponding ECG R peak. Map each
    # matched peak to its R peak before resampling onto the shared clock.
    aligned_ppg_time = _align_ppg_to_ecg_peaks(ecg_time, ecg, ppg_time, ppg)
    if aligned_ppg_time is None:
        warnings.warn(f"No matching ECG R / PPG systolic peaks: {session_dir}")
        return
    start, end = max(ecg_time[0], aligned_ppg_time[0]), min(ecg_time[-1], aligned_ppg_time[-1])
    if end <= start:
        warnings.warn(f"No common signal interval: {session_dir}")
        return
    # Work relative to the overlap start to preserve timestamp precision.
    ecg_time, ppg_time = ecg_time - start, aligned_ppg_time - start
    grid = np.arange(int(np.floor((end - start) * fs)) + 1) / fs
    valid = np.ones(len(grid), dtype=bool)
    for timestamps, native_fs in ((ecg_time, ECG_FS), (ppg_time, PPG_FS)):
        for gap in np.flatnonzero(np.diff(timestamps) > 3.0 / native_fs):
            left = np.searchsorted(grid, timestamps[gap], side="right")
            right = np.searchsorted(grid, timestamps[gap + 1], side="left")
            valid[left:right] = False
    aligned_ecg = resample_signal_cubic(ecg, ECG_FS, fs, sample_times=ecg_time, target_times=grid)
    aligned_ppg = resample_signal_cubic(ppg, PPG_FS, fs, sample_times=ppg_time, target_times=grid)
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if right - left >= 2:
            yield Chunk(subject, name, aligned_ecg[left:right], aligned_ppg[left:right], fs)


def iter_chunks(root: Path, fs: int) -> Iterator[Chunk]:
    players = _players(root)
    for name in sessions(root):
        subject_name = name.split("/")[0]
        subject = int(subject_name) if subject_name.isdecimal() else subject_name
        yield from _session_chunks(players / name, name, subject, fs)


SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
