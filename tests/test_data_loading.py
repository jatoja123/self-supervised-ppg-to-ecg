import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import train
import data.windows
from data import load_training_data, plan_subject_split, split_indices
from data.sources import SOURCES, Chunk, Source

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "lite.yaml"


class FakeSource:
    """A dataset of synthetic, already synchronized recordings at 100 Hz."""

    def __init__(self, subjects=("a", "b", "c", "d"), seconds=20):
        self.subjects = list(subjects)
        self.seconds = seconds
        self.reads = 0

    def sessions(self, root):
        return [f"{s}/session" for s in self.subjects]

    def iter_chunks(self, root, fs):
        self.reads += 1
        t = np.arange(self.seconds * 100) / 100
        for i, subject in enumerate(self.subjects):
            wave = np.sin(2 * np.pi * (1 + 0.1 * i) * t)
            yield Chunk(subject, f"{subject}/session", wave, np.roll(wave, 5), 100)

    def as_source(self):
        return Source(default_root=lambda: Path("fake-root"), sessions=self.sessions,
                      iter_chunks=self.iter_chunks)


class DataLoadingTests(unittest.TestCase):
    def setUp(self):
        self.cache = tempfile.TemporaryDirectory()
        self.addCleanup(self.cache.cleanup)
        patcher = patch.object(data.windows, "CACHE_DIR", Path(self.cache.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fake = FakeSource()
        sources = patch.dict(SOURCES, {"fake": self.fake.as_source()})
        sources.start()
        self.addCleanup(sources.stop)
        self.kwargs = dict(sampling_rate=130, window_seconds=8.0, overlap=0.2)

    def load(self, datasets=("fake",), **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return data.windows.load_windows(list(datasets), **{**self.kwargs, **kwargs})

    def test_shared_preprocessing_resamples_windows_and_normalizes(self):
        ppg, ecg, subjects = self.load()
        self.assertEqual(ppg.shape[1], 1040)
        self.assertEqual(ppg.shape, ecg.shape)
        self.assertEqual(ppg.dtype, np.float32)
        np.testing.assert_allclose(ppg.min(axis=1), -1, atol=1e-6)
        np.testing.assert_allclose(ecg.max(axis=1), 1, atol=1e-6)
        self.assertEqual(sorted(set(subjects)), ["a", "b", "c", "d"])

    def test_second_load_comes_from_cache(self):
        first = self.load()
        second = self.load()
        self.assertEqual(self.fake.reads, 1)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        self.load(rebuild=True)
        self.assertEqual(self.fake.reads, 2)

    def test_cache_is_rebuilt_when_recordings_change(self):
        self.load()
        self.fake.subjects.append("e")
        _, _, subjects = self.load()
        self.assertEqual(self.fake.reads, 2)
        self.assertIn("e", set(subjects))

    def test_cache_depends_on_window_settings(self):
        self.load()
        ppg, _, _ = self.load(window_seconds=4.0)
        self.assertEqual(ppg.shape[1], 520)
        self.assertEqual(self.fake.reads, 2)

    def test_several_datasets_get_prefixed_subject_ids(self):
        other = FakeSource(subjects=("a", "x"))
        with patch.dict(SOURCES, {"other": other.as_source()}):
            ppg, ecg, subjects = self.load(datasets=("fake", "other"))
        self.assertEqual(len(ppg), len(subjects))
        self.assertIn("fake/a", set(subjects))
        self.assertIn("other/a", set(subjects))

    def test_rejects_unknown_or_duplicate_datasets_and_bad_settings(self):
        for datasets, kwargs in ((["missing"], {}), (["fake", "fake"], {}), ([], {}),
                                 (["fake"], {"sampling_rate": 64}),
                                 (["fake"], {"overlap": 1.0})):
            with self.subTest(datasets=datasets, kwargs=kwargs), self.assertRaises(ValueError):
                self.load(datasets, **kwargs)

    def test_training_data_is_split_by_subject(self):
        with contextlib.redirect_stdout(io.StringIO()):
            ppg, ecg, subjects, split = load_training_data(
                ["fake"], **self.kwargs, num_val_subjects=1, num_test_subjects=1,
                held_out_subject="c")
        self.assertEqual(split["test"], ["c"])
        train_idx, val_idx, test_idx = split_indices(subjects, split)
        self.assertEqual(set(subjects[test_idx]), {"c"})
        sets = [set(subjects[i]) for i in (train_idx, val_idx, test_idx)]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_data_fraction_keeps_validation_and_test_fixed(self):
        subjects = list(range(1, 31))
        full = plan_subject_split(subjects, num_val_subjects=2, num_test_subjects=4)
        small = plan_subject_split(subjects, num_val_subjects=2, num_test_subjects=4,
                                   data_fraction=0.25)
        self.assertEqual(full["test"], small["test"])
        self.assertEqual(full["validation"], small["validation"])
        self.assertEqual(len(small["train"]), 6)
        self.assertTrue(set(small["train"]) <= set(full["train"]))

    def test_numeric_subject_id_from_cli_selects_correct_test_subject(self):
        subjects = np.repeat([42, 43, 44], 2)
        split = plan_subject_split(subjects, num_val_subjects=1, num_test_subjects=1,
                                   held_out_subject="44")
        train_idx, val_idx, test_idx = split_indices(subjects, split)
        np.testing.assert_array_equal(subjects[test_idx], [44, 44])
        self.assertFalse(set(subjects[train_idx]) & set(subjects[val_idx]))

    def test_train_cli_check_data_with_another_dataset(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            train.main(["--config", str(CONFIG), "--set", "datasets=[fake]",
                        "--set", "num_val_subjects=1", "--set", "num_test_subjects=1",
                        "--set", "held_out_subject=d", "--set", "data_fraction=1.0",
                        "--set", "check_data=true"])
        self.assertIn("subjects ['d']", output.getvalue())
        self.assertIn("train:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
