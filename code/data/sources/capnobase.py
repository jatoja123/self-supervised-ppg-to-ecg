"""Adapter for CapnoBase IEEE TBME Respiratory Rate Benchmark (ECG + PPG, 300 Hz).

Layout (CSV variant; the root may be any folder above it):
    <root>/.../csv/NNNN_8min_signal.csv  "co2_y","pleth_y","ecg_y"
    <root>/.../csv/NNNN_8min_param.csv   sampling rates (optional; default 300 Hz)

42 cases of 8 min from anaesthesia (29 children, 13 adults; one case per
subject), recorded by one monitor: ECG and PPG share a sample clock. The PPG
delay after the R peak is physiological (0.25-0.55 s), nearly constant within
a case, but can exceed half an RR interval in children. Alignment follows the
Alyx / WESAD convention (every systolic peak onto its R peak) through
data.sources.beat_alignment, which also drops PPG without a clear pulse and
cuts around flat dropouts (2-5 s in some cases). The MATLAB v7.3 files of the
release need h5py and are not read: the CSV files hold the same signals.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np

from data.sources.base import Chunk, Source
from data.sources.beat_alignment import aligned_chunks

DEFAULT_FS = 300.0
ECG_COLUMN, PPG_COLUMN = "ecg_y", "pleth_y"
SIGNAL_SUFFIX, PARAM_SUFFIX = "_signal.csv", "_param.csv"


def default_root() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "CapnoBase"


def _csv_dir(root: Path) -> Path:
    if root.is_dir() and any(root.glob(f"*{SIGNAL_SUFFIX}")):
        return root
    found = sorted({path.parent for path in root.rglob(f"*{SIGNAL_SUFFIX}")}) if root.is_dir() else []
    if not found:
        raise FileNotFoundError(f"No *{SIGNAL_SUFFIX} files under {root}; download the CSV "
                                f"files of the CapnoBase TBME RR benchmark there")
    return found[0]


def sessions(root: Path) -> List[str]:
    """Case names like '0009_8min' for every case with a signal file."""
    return sorted(path.name[:-len(SIGNAL_SUFFIX)] for path in _csv_dir(root).glob(f"*{SIGNAL_SUFFIX}"))


def _read_columns(path: Path, names) -> np.ndarray:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        header = [name.strip() for name in next(rows)]
        missing = set(names) - set(header)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)} in {header}")
        columns = [header.index(name) for name in names]
        return np.array([[float(row[i]) for i in columns] for row in rows if row], dtype=np.float64)


def read_case(directory: Path, name: str) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """(ecg, ppg, ecg_fs, ppg_fs) of one case."""
    values = _read_columns(directory / f"{name}{SIGNAL_SUFFIX}", [ECG_COLUMN, PPG_COLUMN])
    if values.ndim != 2 or len(values) < 2:
        raise ValueError(f"{directory / name}: expected ECG and PPG samples")
    ecg_fs = ppg_fs = DEFAULT_FS
    param = directory / f"{name}{PARAM_SUFFIX}"
    if param.is_file():
        ecg_fs, ppg_fs = _read_columns(param, ["samplingrate_ecg", "samplingrate_pleth"])[0]
    return values[:, 0], values[:, 1], float(ecg_fs), float(ppg_fs)


def iter_chunks(root: Path, fs: int) -> Iterator[Chunk]:
    directory = _csv_dir(root)
    for name in sessions(root):
        ecg, ppg, ecg_fs, ppg_fs = read_case(directory, name)
        if not (np.isfinite(ecg).all() and np.isfinite(ppg).all()):
            warnings.warn(f"{name}: non-finite ECG / PPG samples; skipped")
            continue
        # One case per subject: the case number is the subject ID.
        yield from aligned_chunks(ecg, ppg, name.split("_")[0], name, fs, ecg_fs, ppg_fs)


SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
