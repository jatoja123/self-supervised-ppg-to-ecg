"""Dataset roles and assembling the data of every training stage.

Each selected dataset has a list of roles ('use'):

  split  Main dataset: its SUBJECTS are divided into train / validation / test.
         Only these subjects are ever used for validation and test, and
         num_test_subjects, num_val_subjects, data_fraction and
         held_out_subject apply only to them.
  train  The whole dataset is added to GAN training (never validation/test).
  ssl    The whole dataset is used for SSL pretraining. For a 'split'
         dataset: only its training subjects, so test subjects stay unseen.

Config example (configs/*.yaml):

    datasets:
      alyx:  {use: [split, ssl]}
      bidmc: {use: [ssl, train], dir: D:/datasets/bidmc}

SSL validation always uses the validation subjects of the split dataset(s).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from data.splits import plan_subject_split, split_indices
from data.windows import load_source

ROLES = ("split", "train", "ssl")
DEFAULT_DATASETS = {"alyx": {"use": ["split", "ssl"]}}


def normalize_datasets(datasets) -> Dict[str, dict]:
    """Validate the 'datasets' config value -> {name: {'use': [...], 'dir'?: str}}."""
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("datasets must be a non-empty mapping, e.g. {alyx: {use: [split, ssl]}}")
    result = {}
    for name, spec in datasets.items():
        if not isinstance(spec, dict):
            raise ValueError(f"datasets.{name} must be a mapping like {{use: [split]}}")
        unknown = sorted(set(spec) - {"use", "dir"})
        if unknown:
            raise ValueError(f"datasets.{name}: unknown keys {unknown} (allowed: use, dir)")
        use = spec.get("use")
        use = [use] if isinstance(use, str) else list(use or [])
        bad = sorted(set(use) - set(ROLES))
        if not use or bad or len(set(use)) != len(use):
            raise ValueError(f"datasets.{name}.use must list distinct roles from {list(ROLES)}, got {use}")
        if "split" in use and "train" in use:
            raise ValueError(f"datasets.{name}: 'split' already trains on its training "
                             f"subjects; remove 'train'")
        entry = {"use": [role for role in ROLES if role in use]}
        if spec.get("dir") is not None:
            entry["dir"] = str(spec["dir"])
        result[str(name)] = entry
    if not any("split" in spec["use"] for spec in result.values()):
        raise ValueError("At least one dataset needs the 'split' role (source of validation/test)")
    return result


def public_datasets(datasets: Dict[str, dict]) -> Dict[str, dict]:
    """The config without local directories (safe to log to W&B)."""
    return {name: {"use": list(spec["use"])} for name, spec in datasets.items()}


@dataclass
class Windows:
    ppg: np.ndarray
    ecg: np.ndarray
    subjects: np.ndarray

    def __len__(self):
        return len(self.ppg)

    def take(self, indices) -> "Windows":
        return Windows(self.ppg[indices], self.ecg[indices], self.subjects[indices])

    @staticmethod
    def concat(parts: List["Windows"]) -> "Windows":
        subjects = [p.subjects for p in parts]
        if len({s.dtype.kind for s in subjects}) > 1:   # e.g. int IDs + 'bidmc/3'
            subjects = [s.astype(str) for s in subjects]
        return Windows(np.concatenate([p.ppg for p in parts]),
                       np.concatenate([p.ecg for p in parts]),
                       np.concatenate(subjects))

    def describe(self) -> str:
        return f"{len(self)} windows, {len(np.unique(self.subjects.astype(str)))} subjects"


@dataclass
class TrainingData:
    train: Windows            # GAN training: split-train subjects + 'train' datasets
    validation: Windows       # split-validation subjects only
    test: Windows             # split-test subjects only
    ssl_train_ecg: np.ndarray  # 'ssl' datasets (+ split-train subjects if split has 'ssl')
    ssl_val_ecg: np.ndarray    # split-validation subjects
    split: dict               # subject lists of the split dataset(s)
    sources: Dict[str, Dict[str, str]]  # {stage: {dataset: description}} for logging

    @property
    def window_size(self) -> int:
        return self.train.ppg.shape[1]


def _prefixed(name: str, windows: Windows) -> Windows:
    return Windows(windows.ppg, windows.ecg,
                   np.asarray([f"{name}/{s}" for s in windows.subjects]))


def load_training_data(datasets, *, sampling_rate: int, window_seconds: float, overlap: float,
                       num_val_subjects: int, num_test_subjects: int,
                       data_fraction: float = 1.0, seed: int = 42,
                       held_out_subject=None, rebuild: bool = False) -> TrainingData:
    datasets = normalize_datasets(datasets)
    loaded = {}
    for name, spec in datasets.items():
        ppg, ecg, subjects = load_source(name, spec.get("dir"), sampling_rate=sampling_rate,
                                         window_seconds=window_seconds, overlap=overlap,
                                         rebuild=rebuild)
        loaded[name] = Windows(ppg, ecg, subjects)

    split_names = [name for name, spec in datasets.items() if "split" in spec["use"]]
    # A single split dataset keeps its own IDs (held_out_subject: 44); with
    # several, IDs become '<dataset>/<id>'. Extra datasets are always prefixed.
    for name in datasets:
        if name not in split_names or len(split_names) > 1:
            loaded[name] = _prefixed(name, loaded[name])

    main = Windows.concat([loaded[name] for name in split_names])
    split = plan_subject_split(main.subjects, num_val_subjects=num_val_subjects,
                               num_test_subjects=num_test_subjects, data_fraction=data_fraction,
                               seed=seed, held_out_subject=held_out_subject)
    train_idx, val_idx, test_idx = split_indices(main.subjects, split)
    split_train, validation, test = main.take(train_idx), main.take(val_idx), main.take(test_idx)
    # Every split dataset contributes its own training subjects (they share one split).
    split_train_by_name = {}
    for name in split_names:
        names = {str(s) for s in loaded[name].subjects}
        mask = np.isin(split_train.subjects.astype(str), list(names))
        split_train_by_name[name] = split_train.take(np.flatnonzero(mask))

    train_parts, ssl_parts = [], []
    sources = {"train": {}, "ssl": {}, "validation": {}, "test": {}}
    for name, spec in datasets.items():
        if "split" in spec["use"]:
            part = split_train_by_name[name]
            train_parts.append(part)
            sources["train"][name] = f"training subjects: {part.describe()}"
            if "ssl" in spec["use"]:
                ssl_parts.append(part.ecg)
                sources["ssl"][name] = f"training subjects: {part.describe()}"
        else:
            if "train" in spec["use"]:
                train_parts.append(loaded[name])
                sources["train"][name] = f"whole: {loaded[name].describe()}"
            if "ssl" in spec["use"]:
                ssl_parts.append(loaded[name].ecg)
                sources["ssl"][name] = f"whole: {loaded[name].describe()}"
    sources["validation"] = {"+".join(split_names): validation.describe()}
    sources["test"] = {"+".join(split_names): test.describe()}

    data = TrainingData(
        train=Windows.concat(train_parts), validation=validation, test=test,
        ssl_train_ecg=(np.concatenate(ssl_parts) if ssl_parts
                       else np.empty((0, main.ppg.shape[1]), dtype=np.float32)),
        ssl_val_ecg=validation.ecg, split=split, sources=sources)
    print(f"Split subjects: test={len(split['test'])}, validation={len(split['validation'])}, "
          f"train={len(split['train'])}/{split['available_for_train']} "
          f"(data_fraction={data_fraction})")
    return data
