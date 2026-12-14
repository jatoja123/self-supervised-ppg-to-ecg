"""PyTorch datasets over preprocessed (N, T) windows."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from self_supervised_transformation import apply_transformation


class PairedPPGECGDataset(Dataset):
    """GAN training pairs: (ppg, ecg), each of shape (1, T)."""

    def __init__(self, ppg_segments: np.ndarray, ecg_segments: np.ndarray):
        assert ppg_segments.shape == ecg_segments.shape
        assert ppg_segments.ndim == 2
        self.ppg = torch.from_numpy(np.ascontiguousarray(ppg_segments, dtype=np.float32))
        self.ecg = torch.from_numpy(np.ascontiguousarray(ecg_segments, dtype=np.float32))

    def __len__(self):
        return len(self.ppg)

    def __getitem__(self, idx):
        return self.ppg[idx].unsqueeze(0), self.ecg[idx].unsqueeze(0)


class TransformationRecognitionDataset(Dataset):
    """Six actual ECG transformations, with contiguous labels 0..5.

    Generate on demand to avoid materializing six copies of the recordings.
    Each index has a fixed seed so validation transformations remain stable.
    """
    names = ("noise_addition", "scaling", "temporal_inversion", "permutation", "negation", "time_warping")

    def __init__(self, ecg_segments: np.ndarray, seed: int = 42):
        self.ecg = ecg_segments
        self.seed = seed

    def __len__(self):
        return len(self.ecg) * len(self.names)

    def __getitem__(self, idx):
        sample_idx, label = divmod(idx, len(self.names))
        state = np.random.get_state()
        try:
            np.random.seed((self.seed + idx) % (2 ** 32))
            transformed, _ = apply_transformation(self.ecg[sample_idx], self.names[label])
        finally:
            np.random.set_state(state)
        return torch.from_numpy(transformed.copy()).unsqueeze(0), torch.tensor(label, dtype=torch.long)
