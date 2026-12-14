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
from data import load_training_data, normalize_datasets, plan_subject_split, split_indices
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

    def load(self, name="fake", **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return data.windows.load_source(name, **{**self.kwargs, **kwargs})

    def training_data(self, datasets, **kwargs):
        kwargs = {"num_val_subjects": 1, "num_test_subjects": 1, **self.kwargs, **kwargs}
        with contextlib.redirect_stdout(io.StringIO()):
            return load_training_data(datasets, **kwargs)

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

    def test_rejects_unknown_dataset_and_bad_settings(self):
        for name, kwargs in (("missing", {}), ("fake", {"sampling_rate": 64}),
                             ("fake", {"overlap": 1.0})):
            with self.subTest(name=name, kwargs=kwargs), self.assertRaises(ValueError):
                self.load(name, **kwargs)

    def test_dataset_roles_are_validated(self):
        self.assertEqual(normalize_datasets({"a": {"use": ["ssl", "split"], "dir": "x"}}),
                         {"a": {"use": ["split", "ssl"], "dir": "x"}})
        for bad in ({}, ["fake"], {"a": {"use": []}}, {"a": {"use": ["test"]}},
                    {"a": {"use": ["split", "split"]}}, {"a": {"use": ["split", "train"]}},
                    {"a": {"use": ["split"], "path": "x"}}, {"a": {"use": ["train", "ssl"]}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_datasets(bad)

    def test_split_dataset_is_divided_by_subject(self):
        result = self.training_data({"fake": {"use": ["split", "ssl"]}}, held_out_subject="c")
        self.assertEqual(result.split["test"], ["c"])
        self.assertEqual(set(result.test.subjects), {"c"})
        sets = [set(result.train.subjects), set(result.validation.subjects), {"c"}]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        # SSL uses only training subjects of the split dataset.
        self.assertEqual(len(result.ssl_train_ecg), len(result.train))
        np.testing.assert_array_equal(result.ssl_val_ecg, result.validation.ecg)

    def test_train_and_ssl_datasets_never_reach_validation_or_test(self):
        extra = FakeSource(subjects=("x", "y"))
        ssl_only = FakeSource(subjects=("s",))
        with patch.dict(SOURCES, {"extra": extra.as_source(), "sslonly": ssl_only.as_source()}):
            result = self.training_data({"fake": {"use": ["split"]},
                                         "extra": {"use": ["train", "ssl"]},
                                         "sslonly": {"use": ["ssl"]}}, held_out_subject="c")
        train_subjects = set(result.train.subjects)
        self.assertTrue({"extra/x", "extra/y"} <= train_subjects)
        self.assertNotIn("sslonly/s", train_subjects)
        # Split dataset keeps plain IDs; validation/test come only from it.
        self.assertEqual(set(result.test.subjects), {"c"})
        self.assertTrue(set(result.validation.subjects) <= {"a", "b", "d"})
        # SSL: whole extra + sslonly datasets, nothing from the split dataset.
        per_subject = len(self.load()[0]) // 4
        self.assertEqual(len(result.ssl_train_ecg), 3 * per_subject)

    def test_several_split_datasets_share_one_prefixed_split(self):
        other = FakeSource(subjects=("a", "x"))
        with patch.dict(SOURCES, {"other": other.as_source()}):
            result = self.training_data({"fake": {"use": ["split"]}, "other": {"use": ["split"]}},
                                        held_out_subject="other/a")
        self.assertEqual(set(result.test.subjects), {"other/a"})
        self.assertIn("fake/a", set(result.train.subjects) | set(result.validation.subjects))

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
            train.main(["--config", str(CONFIG), "--set", "datasets={fake: {use: [split]}}",
                        "--set", "num_val_subjects=1", "--set", "num_test_subjects=1",
                        "--set", "held_out_subject=d", "--set", "data_fraction=1.0",
                        # The fake dataset has no 'ssl' role, so SSL pretraining
                        # must be off whatever lite.yaml sets.
                        "--set", "epochs_pretrain=0", "--set", "check_data=true"])
        self.assertIn("test subjects: ['d']", output.getvalue())
        self.assertIn("train:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
