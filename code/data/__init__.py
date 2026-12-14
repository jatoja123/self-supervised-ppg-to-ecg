"""Data pipeline: dataset adapter -> shared preprocessing -> cache -> roles/split -> Dataset.

    sources/<name>.py   raw format + synchronization  -> Chunk (data.sources.base)
    preprocess.py       resample, filter, window, normalize (same for every dataset)
    windows.py          cache/windows/*.npz per dataset
    roles.py            dataset roles (split / train / ssl) -> data of every stage
    splits.py           subject-level train/validation/test split
    datasets.py         torch Dataset classes
"""

from data.datasets import PairedPPGECGDataset, TransformationRecognitionDataset
from data.roles import (DEFAULT_DATASETS, TrainingData, Windows, load_training_data,
                        normalize_datasets, public_datasets)
from data.splits import plan_subject_split, sorted_subjects, split_indices
from data.windows import load_source

__all__ = ["DEFAULT_DATASETS", "TrainingData", "Windows", "load_training_data",
           "normalize_datasets", "public_datasets", "load_source", "plan_subject_split",
           "split_indices", "sorted_subjects", "PairedPPGECGDataset",
           "TransformationRecognitionDataset"]
