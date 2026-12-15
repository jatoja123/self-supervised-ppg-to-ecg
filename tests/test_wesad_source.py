import os
import pickle
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from data.sources import SOURCES, beat_alignment, wesad

ECG_FS, PPG_FS = 700, 64


def synthetic_subject(minutes=6, delay_start=0.9, drift_per_min=-0.025, noisy=(3.0, 4.0), seed=0):
    """Chest ECG spikes and a wrist pulse whose delay after each R peak drifts."""
    rng = np.random.default_rng(seed)
    seconds = minutes * 60
    beats = np.cumsum(0.75 + 0.03 * rng.standard_normal(int(seconds / 0.7)))
    beats = beats[beats < seconds - 2]
    te = np.arange(seconds * ECG_FS) / ECG_FS
    tp = np.arange(seconds * PPG_FS) / PPG_FS
    ecg = 0.02 * rng.standard_normal(len(te))
    bvp = 2 * rng.standard_normal(len(tp))
    for beat in beats:
        i = int(beat * ECG_FS)
        ecg[i - 20:i + 21] += np.exp(-0.5 * (np.arange(-20, 21) / 6) ** 2)
        peak = beat + delay_start + drift_per_min * beat / 60
        j = int(peak * PPG_FS)
        k = np.arange(max(0, j - 20), min(len(tp), j + 21))
        bvp[k] += 100 * np.exp(-0.5 * ((tp[k] - peak) / 0.09) ** 2)
    lo, hi = (int(m * 60 * PPG_FS) for m in noisy)
    bvp[lo:hi] = 150 * rng.standard_normal(hi - lo)   # motion: no visible pulse
    return ecg, bvp, beats


def write_subject(root: Path, name: str, ecg, bvp):
    folder = root / name
    folder.mkdir(parents=True)
    data = {"signal": {"chest": {"ECG": ecg[:, None]}, "wrist": {"BVP": bvp[:, None]}},
            "label": np.zeros(len(ecg), dtype=np.int32), "subject": name}
    with (folder / f"{name}.pkl").open("wb") as stream:
        pickle.dump(data, stream, protocol=2)   # the release uses a Python 2 pickle


class WesadSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ecg, cls.bvp, cls.beats = synthetic_subject()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.chunks = list(beat_alignment.aligned_chunks(cls.ecg, cls.bvp, "S2", "S2", 130,
                                                            ECG_FS, PPG_FS))

    def test_registered(self):
        self.assertIs(SOURCES["wesad"], wesad.SOURCE)

    def test_tracks_drifting_delay(self):
        r = beat_alignment.r_peak_times(self.ecg, ECG_FS)
        centers, delays = beat_alignment.track_delay(
            r, beat_alignment.bandpass_ppg(self.bvp, PPG_FS), PPG_FS)
        known = np.isfinite(delays)
        self.assertGreater(known.mean(), 0.6)
        expected = 0.9 - 0.025 * centers[known] / 60
        np.testing.assert_allclose(delays[known], expected, atol=0.04)

    def test_chunks_skip_noise_and_align_peaks(self):
        self.assertTrue(self.chunks)
        self.assertEqual({(c.subject, c.fs) for c in self.chunks}, {("S2", 130)})
        kept = sum(len(c.ecg) for c in self.chunks) / 130
        self.assertGreater(kept, 3.5 * 60)      # most of the 5 clean minutes
        self.assertLess(kept, 5.2 * 60)         # but not the noisy minute
        offsets = []
        for chunk in self.chunks:
            r, _ = signal.find_peaks(chunk.ecg, height=0.5, distance=40)
            p, _ = signal.find_peaks(chunk.ppg, prominence=40, distance=40)
            for peak in p:
                if len(r):
                    offsets.append(np.min(np.abs(r - peak)))
        self.assertGreater(len(offsets), 200)
        # Every beat is warped onto its R peak (as in the Alyx adapter).
        self.assertLessEqual(np.median(offsets), 1)          # samples at 130 Hz
        self.assertGreater(np.mean(np.array(offsets) <= 2), 0.9)

    def test_reads_subject_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_subject(root, "S2", self.ecg, self.bvp)
            (root / "S3").mkdir()                             # no pickle: ignored
            self.assertEqual(wesad.sessions(root), ["S2"])
            ecg, bvp = wesad.read_pickle(root / "S2" / "S2.pkl")
            np.testing.assert_array_equal(ecg, self.ecg)
            np.testing.assert_array_equal(bvp, self.bvp)

    def test_refuses_pickles_with_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "S2.pkl"
            path.write_bytes(pickle.dumps({"f": os.getcwd}))
            with self.assertRaises(pickle.UnpicklingError):
                wesad.read_pickle(path)

    def test_missing_directory_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            wesad.sessions(Path("does-not-exist"))


if __name__ == "__main__":
    unittest.main()
