"""Automated tests for Live Model Training callbacks and status tracking."""
import tempfile
import unittest
from pathlib import Path

from training.training_callbacks import LiveTrainingTracker


class TestTrainingStatus(unittest.TestCase):
    def test_live_tracker_records_real_epoch_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracker = LiveTrainingTracker(status_path=Path(tmp) / "status.json")
            tracker.start_run("run_test", total_epochs=3, engine="Test 1D CNN", train_samples=100, val_samples=20)
            self.assertTrue(tracker.is_running())

            tracker.on_batch_end(epoch=1, batch=2, total_batches=4)
            tracker.on_epoch_end(epoch=1, train_loss=0.82, train_acc=0.65, val_loss=0.75, val_acc=0.70, checkpoint_saved=True)
            snap = tracker.get_status()
            self.assertEqual(snap["current_epoch"], 1)
            self.assertEqual(len(snap["epochs_history"]), 1)
            self.assertAlmostEqual(snap["val_accuracy"], 0.70)
            self.assertTrue(snap["checkpoint_saved"])

            tracker.complete_run("v2", promoted=True)
            done = tracker.get_status()
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["version_id"], "v2")
            self.assertEqual(done["progress_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
