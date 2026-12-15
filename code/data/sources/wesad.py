"""Adapter for WESAD (RespiBAN chest ECG 700 Hz + Empatica E4 wrist BVP 64 Hz).

Layout: <root>/SX/SX.pkl  (S2..S17; other files of the release are not needed)

SX.pkl holds both devices already cut to a common start, but they were aligned
only once: the PPG delay after the R peak then wanders by up to ~30 ms/min,
in both directions, by more than one RR interval over a session. And the
wrist PPG is often unusable (motion; ~2% clean windows during the TSST).
This adapter reads the pickle with an unpickler that admits only numpy
arrays; tracking the delay, warping every beat onto its R peak and dropping
PPG without a clear pulse happen in data.sources.beat_alignment.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np

from data.sources.base import Chunk, Source
from data.sources.beat_alignment import aligned_chunks

ECG_FS, PPG_FS = 700, 64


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


def iter_chunks(root: Path, fs: int) -> Iterator[Chunk]:
    for name in sessions(root):
        ecg, bvp = read_pickle(root / name / f"{name}.pkl")
        yield from aligned_chunks(ecg, bvp, name, name, fs, ECG_FS, PPG_FS)


SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
