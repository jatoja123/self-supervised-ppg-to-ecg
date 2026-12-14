"""Subject-level split: fixed validation/test sizes, data_fraction for train."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np


def _subject_sort_key(subject):
    text = str(subject)
    return (not text.isdigit(), int(text) if text.isdigit() else 0, text)


def sorted_subjects(subjects) -> list:
    """Unique subjects (compared as strings), numeric IDs first in numeric order."""
    unique = {}
    for s in subjects:
        s = s.item() if hasattr(s, "item") else s   # numpy scalar -> Python value
        unique.setdefault(str(s), s)
    return sorted(unique.values(), key=_subject_sort_key)


def _as_subject_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return [value]


def plan_subject_split(available_subjects, *, num_val_subjects: int, num_test_subjects: int,
                       data_fraction: float = 1.0, seed: int = 42,
                       held_out_subject=None) -> Dict[str, list]:
    """Assign SUBJECTS (never single windows) to train/validation/test.

    1. Test: subjects from held_out_subject (if given), filled up to
       num_test_subjects by a seeded random draw from all subjects.
    2. Validation: the next num_val_subjects subjects of the same draw.
    3. Train: ceil(data_fraction * remaining) of the REMAINING subjects.

    Validation/test do not depend on data_fraction, so changing data_fraction
    changes only the training set. Training subsets are nested: the subjects
    used with data_fraction=0.1 are also used with data_fraction=0.2.
    """
    if not 0 < data_fraction <= 1:
        raise ValueError("data_fraction must be in (0, 1]")
    unique = sorted_subjects(available_subjects)
    n_fixed = num_val_subjects + num_test_subjects
    if len(unique) <= n_fixed:
        raise ValueError(
            f"Found {len(unique)} subjects, but num_test_subjects + num_val_subjects = "
            f"{n_fixed}; at least one subject must remain for training")

    by_name = {str(s): s for s in unique}
    forced = []
    for subject in _as_subject_list(held_out_subject):
        if str(subject) not in by_name:
            raise ValueError(f"held_out_subject={subject} not found in available subjects")
        if by_name[str(subject)] not in forced:
            forced.append(by_name[str(subject)])
    if len(forced) > num_test_subjects:
        raise ValueError(f"held_out_subject lists {len(forced)} subjects, "
                         f"but num_test_subjects={num_test_subjects}")

    forced_names = {str(s) for s in forced}
    rest = [s for s in unique if str(s) not in forced_names]
    order = [rest[int(i)] for i in np.random.default_rng(seed).permutation(len(rest))]

    n_fill = num_test_subjects - len(forced)
    test = forced + order[:n_fill]
    val = order[n_fill:n_fill + num_val_subjects]
    pool = order[n_fill + num_val_subjects:]
    # Small epsilon: 0.1 * 30 = 3.0000000000000004 must give 3, not 4.
    n_train = min(len(pool), max(1, math.ceil(len(pool) * data_fraction - 1e-9)))
    train = pool[:n_train]

    return {
        "train": sorted_subjects(train),
        "validation": sorted_subjects(val),
        "test": sorted_subjects(test),
        "available_for_train": len(pool),
    }


def split_indices(subject_ids: np.ndarray, split: Dict[str, list]):
    """Window indices for each split; every window of a subject stays in one split."""
    ids = np.asarray(subject_ids).astype(str)
    result = {}
    for name in ("train", "validation", "test"):
        idx = np.where(np.isin(ids, [str(s) for s in split[name]]))[0]
        if not len(idx):
            raise ValueError(f"The {name} split has no windows (subjects: {split[name]})")
        result[name] = idx
    return result["train"], result["validation"], result["test"]
