"""Adapter for BIDMC PPG and Respiration (MIMIC II bedside monitors, 125 Hz).

Layout (CSV variant of the PhysioNet release; the root may be any folder above it):
    <root>/.../bidmc_csv/bidmc_NN_Signals.csv   Time [s], PLETH, II, ... (column order varies)
    <root>/.../bidmc_csv/bidmc_NN_Fix.txt       age, gender, MIMIC II patient ID, ...

Unlike Who is Alyx?, ECG (lead II) and PPG come from one monitor and share
one sample clock: no gaps, no drift. The PPG is however delayed by a constant
~0.55-0.8 s per recording (pulse transit time plus monitor processing),
longer than many RR intervals. This adapter:
  1. reads lead II and PLETH by column name,
  2. estimates the constant PPG delay of the recording by cross-correlating
     the R-peak train with the PPG and shifts the PPG back by it, so systolic
     peaks land on R peaks as in the Alyx adapter,
  3. cuts the recording around saturation (> RAIL_SECONDS on the signal's
     minimum or maximum) and dropouts (> FLAT_SECONDS of identical samples
     anywhere) in either signal. Kept: 1-3 sample clipping of R tips (many
     recordings) and short quantization plateaus of low-amplitude signals,
  4. skips recordings whose ECG sits on its rails for > MAX_RAIL_FRACTION.
The subject is the MIMIC II patient ID: three patients have several records.
Resampling to the target rate happens in data.preprocess.
"""

from __future__ import annotations

import csv
import re
import warnings
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
from scipy import signal

from data.sources.base import Chunk, Source

FS = 125
ECG_COLUMN, PPG_COLUMN = "II", "PLETH"
# Search window for the PPG delay. Narrower than the shortest RR interval
# (0.48 s) so that the next beat cannot be matched instead; the measured
# delays of all usable recordings are 0.54-0.82 s.
LAG_RANGE = (0.45, 0.90)
RAIL_SECONDS = 0.1         # longer run on the min/max value = saturation
FLAT_SECONDS = 0.5         # longer run of identical values anywhere = dropout
FLAT_MARGIN_SECONDS = 1.0  # also discard this much around such a stretch
MAX_RAIL_FRACTION = 0.10   # skip a recording whose ECG is mostly clipped
SIGNALS_SUFFIX = "_Signals.csv"


def default_root() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "BIDMC"


def _csv_dir(root: Path) -> Path:
    if root.name == "bidmc_csv" and root.is_dir():
        return root
    found = sorted(root.rglob("bidmc_csv")) if root.is_dir() else []
    if not found:
        raise FileNotFoundError(f"No bidmc_csv directory under {root}; extract "
                                f"bidmc-ppg-and-respiration-dataset-1.0.0.zip there")
    return found[0]


def sessions(root: Path) -> List[str]:
    """'bidmc_NN' for every recording that has a signals file."""
    found = sorted(path.name[:-len(SIGNALS_SUFFIX)]
                   for path in _csv_dir(root).glob(f"bidmc_*{SIGNALS_SUFFIX}"))
    if not found:
        raise FileNotFoundError(f"No bidmc_*{SIGNALS_SUFFIX} files in {_csv_dir(root)}")
    return found


def read_signals(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """(ecg lead II, ppg) of one *_Signals.csv; columns are found by name."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        header = [name.strip() for name in next(rows)]
        missing = {ECG_COLUMN, PPG_COLUMN} - set(header)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)} in {header}")
        columns = [header.index(ECG_COLUMN), header.index(PPG_COLUMN)]
        values = np.array([[float(row[i]) for i in columns] for row in rows if row],
                          dtype=np.float64)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected finite ECG and PPG samples")
    return values[:, 0], values[:, 1]


def read_subject(path: Path, fallback: str) -> str:
    """MIMIC II patient ID from *_Fix.txt (e.g. 's03386'), or the record name."""
    if path.is_file():
        match = re.search(r"wdb ID:\s*(\S+)", path.read_text(encoding="utf-8"))
        if match:
            return match.group(1)
    warnings.warn(f"No MIMIC II patient ID in {path}; using {fallback} as subject")
    return fallback


def _r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    b, a = signal.butter(2, [8, 30], btype="band", fs=fs)
    envelope = np.abs(signal.filtfilt(b, a, ecg))
    height = 0.4 * np.percentile(envelope, 99.5)
    if height <= 1e-8:
        return np.empty(0, dtype=int)
    peaks, _ = signal.find_peaks(envelope, distance=int(0.3 * fs), height=height)
    return peaks


def estimate_ppg_delay(ecg: np.ndarray, ppg: np.ndarray, fs: float = FS,
                       lag_range: Tuple[float, float] = LAG_RANGE) -> Optional[float]:
    """Constant delay (s) of the PPG systolic peaks after the ECG R peaks.

    Cross-correlates a band-passed R-peak impulse train with the band-passed
    PPG over lag_range. None when there are too few beats or the best lag
    lies on the edge of the range (no clear peak inside it).
    """
    peaks = _r_peaks(ecg, fs)
    if len(peaks) < 10:
        return None
    b, a = signal.butter(4, [0.5, 8], btype="band", fs=fs)
    train = np.zeros(len(ecg))
    train[peaks] = 1.0
    train = signal.filtfilt(b, a, np.convolve(train, np.hanning(15), mode="same"))
    ppg = signal.filtfilt(b, a, ppg)
    lags = np.arange(int(np.ceil(lag_range[0] * fs)), int(np.floor(lag_range[1] * fs)) + 1)
    score = np.array([np.dot(train[:len(train) - k], ppg[k:]) for k in lags])
    best = int(np.argmax(score))
    if best in (0, len(lags) - 1) or score[best] <= 0:
        return None
    return lags[best] / fs


def _flat_mask(x: np.ndarray, fs: float) -> np.ndarray:
    """True in (and near) saturated or dropped-out stretches of x."""
    same = np.r_[False, np.diff(x) == 0]
    edges = np.diff(np.r_[0, same.astype(np.int8), 0])
    bad = np.zeros(len(x), dtype=bool)
    margin = int(FLAT_MARGIN_SECONDS * fs)
    low, high = x.min(), x.max()
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        start = left - 1            # first sample of the run of identical values
        seconds = (right - start) / fs
        on_rail = x[start] in (low, high)
        if seconds > FLAT_SECONDS or (on_rail and seconds > RAIL_SECONDS):
            bad[max(0, start - margin):right + margin] = True
    return bad


def rail_fraction(x: np.ndarray) -> float:
    """Fraction of samples equal to the signal's minimum or maximum."""
    return float(np.mean((x == x.min()) | (x == x.max())))


def record_chunks(ecg: np.ndarray, ppg: np.ndarray, subject, name: str,
                  fs: float = FS) -> Iterator[Chunk]:
    """Delay-corrected, saturation-free chunks of one recording."""
    if rail_fraction(ecg) > MAX_RAIL_FRACTION:
        warnings.warn(f"{name}: {100 * rail_fraction(ecg):.0f}% of ECG samples clipped; skipped")
        return
    delay = estimate_ppg_delay(ecg, ppg, fs)
    if delay is None:
        warnings.warn(f"{name}: no clear PPG delay in {LAG_RANGE} s; skipped")
        return
    shift = int(round(delay * fs))
    # PPG sample k + shift belongs to the beat of ECG sample k.
    ecg, ppg = ecg[:len(ecg) - shift], ppg[shift:]
    valid = ~(_flat_mask(ecg, fs) | _flat_mask(ppg, fs))
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if right - left >= 2:
            yield Chunk(subject, name, ecg[left:right].copy(), ppg[left:right].copy(), fs)


def iter_chunks(root: Path, fs: int) -> Iterator[Chunk]:
    # The target rate is ignored: data.preprocess resamples 125 Hz chunks.
    directory = _csv_dir(root)
    for name in sessions(root):
        ecg, ppg = read_signals(directory / f"{name}{SIGNALS_SUFFIX}")
        subject = read_subject(directory / f"{name}_Fix.txt", fallback=name)
        yield from record_chunks(ecg, ppg, subject, name)


SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
