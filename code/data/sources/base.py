"""Contract between dataset adapters and the shared preprocessing.

An adapter knows ONE raw format. It reads recordings, synchronizes ECG and
PPG and yields continuous, gap-free chunks on a shared uniform clock. It does
NOT filter, window or normalize: that is the job of data.preprocess.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Union

import numpy as np


@dataclass
class Chunk:
    """A continuous, synchronized PPG/ECG fragment of one recording."""
    subject: Union[int, str]   # participant ID; all chunks of a person share it
    session: str               # recording name, used only in messages
    ecg: np.ndarray            # 1-D, same length as ppg
    ppg: np.ndarray
    fs: float                  # sampling rate of both signals (Hz)

    def __post_init__(self):
        if self.ecg.ndim != 1 or self.ecg.shape != self.ppg.shape:
            raise ValueError(f"{self.session}: ECG and PPG must be 1-D arrays of equal length")


@dataclass(frozen=True)
class Source:
    """A registered dataset: where it lives and how to read it."""
    default_root: Callable[[], Path]
    # Cheap listing of the recordings (no signal reading). A change in this
    # list invalidates the window cache of the source.
    sessions: Callable[[Path], List[str]]
    # (root, target sampling rate) -> chunks. The rate is a hint so adapters
    # that interpolate anyway can do it once; others may ignore it.
    iter_chunks: Callable[[Path, int], Iterable[Chunk]]
