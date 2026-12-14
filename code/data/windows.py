"""Raw dataset -> cached windows -> arrays for training.

The first run for a given (dataset, directory, sampling rate, window, overlap)
reads the raw files, preprocesses them and saves
cache/windows/<dataset>_<hash>.npz. Later runs load that file in seconds.
The cache is rebuilt automatically when the list of recordings changes, or
when rebuild=True. Bump CACHE_VERSION after changing preprocessing code.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from data.preprocess import check_params, chunk_to_windows, window_size
from data.sources import SOURCES

CACHE_VERSION = 1
CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "windows"

Arrays = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _cache_path(name: str, root: Path, sampling_rate: int, window_seconds: float,
                overlap: float) -> Path:
    key = json.dumps({"version": CACHE_VERSION, "root": str(root.resolve()),
                      "fs": sampling_rate, "window": float(window_seconds),
                      "overlap": float(overlap)}, sort_keys=True)
    return CACHE_DIR / f"{name}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"


def build_source(name: str, root: Path, *, sampling_rate: int, window_seconds: float,
                 overlap: float) -> Arrays:
    """Read and preprocess every recording of one dataset (no cache)."""
    n = window_size(sampling_rate, window_seconds)
    ppg_parts, ecg_parts, subjects = [], [], []
    for chunk in SOURCES[name].iter_chunks(root, sampling_rate):
        ppg, ecg = chunk_to_windows(chunk, sampling_rate, window_seconds, overlap)
        if len(ppg):
            ppg_parts.append(ppg)
            ecg_parts.append(ecg)
            subjects.extend([chunk.subject] * len(ppg))
    if not ppg_parts:
        raise ValueError(f"{name}: no usable paired windows; check timestamps, "
                         f"gaps and recording lengths in {root}")
    ppg, ecg = np.concatenate(ppg_parts), np.concatenate(ecg_parts)
    if ppg.shape[1] != n or not np.isfinite(ppg).all() or not np.isfinite(ecg).all():
        raise ValueError(f"{name}: preprocessing produced invalid windows")
    return ppg, ecg, np.asarray(subjects)


def load_source(name: str, root: Optional[Union[str, Path]] = None, *, sampling_rate: int,
                window_seconds: float, overlap: float, rebuild: bool = False) -> Arrays:
    """Windows of one dataset, from the cache when it is up to date."""
    if name not in SOURCES:
        raise ValueError(f"Unknown dataset {name!r}; available: {sorted(SOURCES)}")
    check_params(sampling_rate, window_seconds, overlap)
    source = SOURCES[name]
    root = Path(root) if root is not None else source.default_root()
    sessions = source.sessions(root)
    path = _cache_path(name, root, sampling_rate, window_seconds, overlap)

    if path.exists() and not rebuild:
        with np.load(path) as cached:
            if cached["sessions"].tolist() == sessions:
                print(f"{name}: {len(cached['ppg'])} windows from cache {path}")
                return cached["ppg"], cached["ecg"], cached["subjects"]
        print(f"{name}: recordings changed since the cache was built; rebuilding")

    started = time.perf_counter()
    print(f"{name}: preprocessing {len(sessions)} recordings from {root} ...")
    ppg, ecg, subjects = build_source(name, root, sampling_rate=sampling_rate,
                                      window_seconds=window_seconds, overlap=overlap)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, ppg=ppg, ecg=ecg, subjects=subjects, sessions=np.asarray(sessions))
    os.replace(temp, path)
    print(f"{name}: {len(ppg)} windows, {len(np.unique(subjects))} subjects in "
          f"{time.perf_counter() - started:.0f}s; saved {path}")
    return ppg, ecg, subjects


def load_windows(datasets: Sequence[str], data_dirs: Optional[Dict[str, Union[str, Path]]] = None,
                 *, sampling_rate: int, window_seconds: float, overlap: float,
                 rebuild: bool = False) -> Arrays:
    """Concatenate the windows of several datasets.

    With more than one dataset, subject IDs become '<dataset>/<id>' so people
    from different datasets never share an ID.
    """
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError(f"Select at least one dataset, each once (got {list(datasets)})")
    data_dirs = data_dirs or {}
    unknown = sorted(set(data_dirs) - set(datasets))
    if unknown:
        raise ValueError(f"data_dirs given for unselected datasets: {unknown}")
    parts = [(name, load_source(name, data_dirs.get(name), sampling_rate=sampling_rate,
                                window_seconds=window_seconds, overlap=overlap, rebuild=rebuild))
             for name in datasets]
    if len(parts) == 1:
        return parts[0][1]
    ppg = np.concatenate([p for _, (p, _, _) in parts])
    ecg = np.concatenate([e for _, (_, e, _) in parts])
    subjects = np.concatenate([[f"{name}/{s}" for s in ids] for name, (_, _, ids) in parts])
    return ppg, ecg, subjects
