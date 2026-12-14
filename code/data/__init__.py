"""Data pipeline: dataset adapter -> shared preprocessing -> cache -> split -> Dataset.

    sources/<name>.py   raw format + synchronization  -> Chunk (data.sources.base)
    preprocess.py       resample, filter, window, normalize (same for every dataset)
    windows.py          cache/windows/*.npz, concatenation of several datasets
    splits.py           subject-level train/validation/test split
    datasets.py         torch Dataset classes
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from data.datasets import PairedPPGECGDataset, TransformationRecognitionDataset
from data.splits import plan_subject_split, sorted_subjects, split_indices
from data.windows import load_windows


def load_training_data(datasets: Sequence[str],
                       data_dirs: Optional[Dict[str, Union[str, Path]]] = None, *,
                       sampling_rate: int, window_seconds: float, overlap: float,
                       num_val_subjects: int, num_test_subjects: int,
                       data_fraction: float = 1.0, seed: int = 42,
                       held_out_subject=None, rebuild: bool = False):
    """Windows of the selected subjects and their split.

    Returns (ppg, ecg, subject_ids, split); arrays contain only subjects
    assigned to train, validation or test.
    """
    ppg, ecg, subject_ids = load_windows(datasets, data_dirs, sampling_rate=sampling_rate,
                                         window_seconds=window_seconds, overlap=overlap,
                                         rebuild=rebuild)
    split = plan_subject_split(subject_ids, num_val_subjects=num_val_subjects,
                               num_test_subjects=num_test_subjects, data_fraction=data_fraction,
                               seed=seed, held_out_subject=held_out_subject)
    selected = [str(s) for s in split["train"] + split["validation"] + split["test"]]
    mask = np.isin(subject_ids.astype(str), selected)
    print(f"Subjects: test={len(split['test'])}, validation={len(split['validation'])}, "
          f"train={len(split['train'])}/{split['available_for_train']} "
          f"(data_fraction={data_fraction}); {int(mask.sum())} windows")
    return ppg[mask], ecg[mask], subject_ids[mask], split


__all__ = ["load_training_data", "load_windows", "plan_subject_split", "split_indices",
           "sorted_subjects", "PairedPPGECGDataset", "TransformationRecognitionDataset"]
