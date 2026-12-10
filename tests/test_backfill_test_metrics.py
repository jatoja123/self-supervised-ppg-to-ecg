import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import backfill_test_metrics as backfill
import eval as evaluation
from train import ModelConfig


class BackfillTests(unittest.TestCase):
    def test_run_id_has_priority_and_conflicting_id_is_not_matched_by_name(self):
        with tempfile.TemporaryDirectory() as root:
            run_dir = Path(root) / "run_name"
            (run_dir / "wandb" / "run-20261104_200933-abc123").mkdir(parents=True)
            (run_dir / "best_model.pt").touch()
            by_id, by_name = backfill.index_checkpoints(Path(root))
            self.assertEqual(backfill.checkpoint_for_run(
                SimpleNamespace(id="abc123", name="renamed"), by_id, by_name),
                run_dir / "best_model.pt")
            self.assertIsNone(backfill.checkpoint_for_run(
                SimpleNamespace(id="other", name="run_name"), by_id, by_name))

    def test_config_mismatch_blocks_wrong_checkpoint(self):
        cfg = ModelConfig(data_fraction=0.1, seed=7)
        run = SimpleNamespace(config={"data_fraction": 1.0, "seed": 7})
        matched, reason = backfill.matches_wandb_config(run, cfg)
        self.assertFalse(matched)
        self.assertIn("data_fraction", reason)

    def test_frechet_handles_full_window_without_recursion(self):
        signal = np.sin(np.arange(512) / 20)
        self.assertEqual(evaluation.discrete_frechet_distance(signal, signal), 0.0)

    def test_dtw_identical_signals_is_zero(self):
        signal = np.sin(np.arange(200) / 10)
        self.assertEqual(evaluation.dtw_distance(signal, signal), 0.0)

    def test_dtw_is_symmetric_and_not_above_pointwise_error(self):
        t = np.arange(200)
        a, b = np.sin(t / 10), np.sin((t - 8) / 10)  # b is a delayed copy of a
        dtw = evaluation.dtw_distance(a, b)
        self.assertAlmostEqual(dtw, evaluation.dtw_distance(b, a))
        # The diagonal path is allowed, so DTW <= mean |a - b|; a pure delay is much smaller.
        self.assertLess(dtw, np.mean(np.abs(a - b)) / 2)

    def test_dtw_hand_computed_value(self):
        # Cost matrix |x_i - y_j|: every path must end in cell (2, 2) with cost 1 and must
        # cross (1, 1) or (2, 1), also with cost 1 -> best total 2, divided by len 3.
        self.assertAlmostEqual(evaluation.dtw_distance(np.array([0., 0., 2.]),
                                                       np.array([0., 1., 1.])), 2 / 3)

    def test_dtw_is_in_dataset_summary(self):
        rng = np.random.default_rng(0)
        real = rng.uniform(-1, 1, (3, 130)).astype(np.float32)
        df, summary = evaluation.evaluate_dataset(real, real, fs=130.0)
        self.assertEqual(df["DTW"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(summary.DTW_mean, 0.0)


if __name__ == "__main__":
    unittest.main()
