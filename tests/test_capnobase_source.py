import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from data.sources import SOURCES, beat_alignment, capnobase

FS = 300


def synthetic_case(seconds=120, delay=0.3, rr=0.45, dropout=(60.0, 63.0), seed=0):
    """A child-like case: fast heart rate, PPG pulse `delay` s after each R peak."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * FS) / FS
    beats = np.cumsum(rr + 0.01 * rng.standard_normal(int(seconds / rr)))
    beats = beats[beats < seconds - 1]
    ecg = 0.02 * rng.standard_normal(len(t))
    ppg = np.zeros(len(t))
    for beat in beats:
        ecg += np.exp(-0.5 * ((t - beat) / 0.008) ** 2)
        ppg += np.exp(-0.5 * ((t - beat - delay) / 0.06) ** 2)
    ppg = np.round(np.maximum(ppg, 0.15), 2)   # troughs clipped in every beat (as in 0009)
    lo, hi = (int(s * FS) for s in dropout)
    ecg[lo:hi] = ecg[lo]                        # monitor dropout in both signals
    ppg[lo:hi] = ppg[lo]
    return ecg, ppg


def write_case(directory: Path, name: str, ecg, ppg, with_param=True):
    lines = ['"co2_y","pleth_y","ecg_y"']   # column order of the release
    lines += [f"0.1,{p:.2f},{e:.4f}" for e, p in zip(ecg, ppg)]
    (directory / f"{name}_signal.csv").write_text("\n".join(lines) + "\n")
    if with_param:
        (directory / f"{name}_param.csv").write_text(
            '"samplingrate_pleth","samplingrate_co2","samplingrate_ecg","case_id","case_ventilation"\n'
            f'{FS},{FS},{FS},"{name}","spontaneous"\n')


class CapnobaseSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root / "data" / "csv"
        self.csv.mkdir(parents=True)
        self.ecg, self.ppg = synthetic_case()

    def test_registered(self):
        self.assertIs(SOURCES["capnobase"], capnobase.SOURCE)

    def test_reads_cases_and_uses_case_as_subject(self):
        write_case(self.csv, "0009_8min", self.ecg, self.ppg)
        write_case(self.csv, "0312_8min", self.ecg, self.ppg, with_param=False)
        (self.csv / "0016_8min_meta.csv").write_text('"subject_age"\n2\n')   # no signal: ignored
        self.assertEqual(capnobase.sessions(self.root), ["0009_8min", "0312_8min"])
        ecg, ppg, ecg_fs, ppg_fs = capnobase.read_case(self.csv, "0312_8min")
        self.assertEqual((ecg_fs, ppg_fs), (300.0, 300.0))   # default without param file
        np.testing.assert_allclose(ppg, self.ppg)
        chunks = list(capnobase.iter_chunks(self.root, 130))
        self.assertEqual({c.subject for c in chunks}, {"0009", "0312"})
        self.assertEqual({c.fs for c in chunks}, {130})

    def test_dropout_is_cut_clipping_kept_and_peaks_aligned(self):
        chunks = list(beat_alignment.aligned_chunks(self.ecg, self.ppg, "0009", "0009_8min",
                                                    130, FS, FS))
        kept = sum(len(c.ecg) for c in chunks) / 130
        self.assertGreater(kept, 105)    # the trough clipping in every beat stays
        self.assertLess(kept, 117)       # 3 s dropout plus margins is gone
        offsets = []
        for chunk in chunks:
            r, _ = signal.find_peaks(chunk.ecg, height=0.5, distance=30)
            p, _ = signal.find_peaks(chunk.ppg, prominence=0.3, distance=30)
            offsets += [np.min(np.abs(r - peak)) for peak in p if len(r)]
        self.assertGreater(len(offsets), 150)
        self.assertLessEqual(np.median(offsets), 1)
        self.assertGreater(np.mean(np.array(offsets) <= 2), 0.9)

    def test_missing_files_are_reported(self):
        with self.assertRaises(FileNotFoundError):
            capnobase.sessions(self.root)


class FlatMaskTests(unittest.TestCase):
    def test_rail_runs_count_only_when_long_enough(self):
        x = np.sin(np.arange(3000) / 20.0)
        x[1000:1060] = x.max()                    # 0.2 s on the rail at 300 Hz
        self.assertTrue(beat_alignment.flat_mask(x, FS)[1030])
        self.assertFalse(beat_alignment.flat_mask(x, FS, rail_seconds=0.5)[1030])


if __name__ == "__main__":
    unittest.main()
