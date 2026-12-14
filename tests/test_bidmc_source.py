import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from data.sources import SOURCES, bidmc

FS = 125


def synthetic_record(seconds=60, delay=0.65, rr=0.7, seed=0):
    """Lead II-like spikes and a PPG pulse that follows each beat by `delay` s."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    beats = np.arange(0.3, seconds, rr)
    ecg = 0.3 + 0.01 * rng.standard_normal(len(t))
    ppg = np.full(len(t), 0.4)
    for beat in beats:
        ecg += np.exp(-0.5 * ((t - beat) / 0.012) ** 2)
        ppg += 0.3 * np.exp(-0.5 * ((t - beat - delay) / 0.08) ** 2)
    return ecg, ppg


def write_record(directory: Path, number: int, ecg, ppg, patient="s01234"):
    # Column order differs between BIDMC files; II and PLETH are read by name.
    lines = ["Time [s], RESP, PLETH, V, II"]
    lines += [f"{i / FS:.3f},0.5,{p:.5f},0.1,{e:.5f}" for i, (e, p) in enumerate(zip(ecg, ppg))]
    (directory / f"bidmc_{number:02d}_Signals.csv").write_text("\n".join(lines) + "\n")
    (directory / f"bidmc_{number:02d}_Fix.txt").write_text(
        f"bidmc_{number:02d}\nAge: 70\nMIMIC II matched wdb ID: {patient}\n")


class BidmcSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root / "release" / "bidmc_csv"
        self.csv.mkdir(parents=True)

    def test_registered(self):
        self.assertIs(SOURCES["bidmc"], bidmc.SOURCE)

    def test_delay_is_estimated_within_one_sample(self):
        for delay, rr in ((0.55, 0.5), (0.65, 0.7), (0.8, 0.95)):
            ecg, ppg = synthetic_record(delay=delay, rr=rr)
            with self.subTest(delay=delay, rr=rr):
                self.assertAlmostEqual(bidmc.estimate_ppg_delay(ecg, ppg), delay, delta=1.5 / FS)

    def test_reads_by_column_name_and_uses_patient_id(self):
        write_record(self.csv, 1, *synthetic_record(), patient="s03386")
        write_record(self.csv, 2, *synthetic_record(seed=1), patient="s03386")
        self.assertEqual(bidmc.sessions(self.root), ["bidmc_01", "bidmc_02"])
        chunks = list(bidmc.iter_chunks(self.root, 130))
        self.assertEqual({c.subject for c in chunks}, {"s03386"})
        self.assertEqual({c.fs for c in chunks}, {FS})
        # One chunk per record, shortened by the 0.65 s delay.
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0].ecg), 60 * FS - round(0.65 * FS))

    def test_shift_puts_ppg_peaks_on_r_peaks(self):
        ecg, ppg = synthetic_record()
        chunk, = bidmc.record_chunks(ecg, ppg, "s", "bidmc_01")
        r = np.flatnonzero((chunk.ecg[1:-1] > chunk.ecg[:-2]) & (chunk.ecg[1:-1] > chunk.ecg[2:])
                           & (chunk.ecg[1:-1] > 0.8)) + 1
        for peak in r[1:-1]:
            window = chunk.ppg[peak - 20:peak + 21]
            self.assertLessEqual(abs(int(np.argmax(window)) - 20), 2)

    def test_saturation_is_cut_but_r_tip_clipping_is_kept(self):
        ecg, ppg = synthetic_record()
        ecg = np.minimum(ecg, 1.1)            # every R tip clipped for a few samples
        ecg[30 * FS:31 * FS] = ecg.max()      # 1 s on the rail
        chunks = list(bidmc.record_chunks(ecg, ppg, "s", "bidmc_01"))
        self.assertEqual(len(chunks), 2)
        kept = sum(len(c.ecg) for c in chunks)
        self.assertLess(kept, 60 * FS - 3 * FS)   # the rail run plus 1 s margins is gone
        self.assertGreater(kept, 60 * FS - 4 * FS)

    def test_mostly_clipped_record_is_skipped(self):
        ecg, ppg = synthetic_record()
        ecg = np.clip(ecg, 0.32, 1.0)         # baseline noise on the lower rail
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(list(bidmc.record_chunks(ecg, ppg, "s", "bidmc_01")), [])
        self.assertIn("clipped", str(caught[0].message))

    def test_missing_directory_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            bidmc.sessions(self.root / "nothing")


if __name__ == "__main__":
    unittest.main()
