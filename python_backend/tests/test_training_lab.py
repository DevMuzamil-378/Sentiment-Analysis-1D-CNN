"""Automated tests for Interactive Sentiment Training Lab validation, approval, and test-set safety."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from config import TEST_SPLIT_PATH
from src.database import SentimentDatabase
from src.dataset_service import DatasetLabService


class TestTrainingLab(unittest.TestCase):
    def test_add_dedup_approve_and_test_set_untouched(self):
        test_hash_before = hashlib.sha256(TEST_SPLIT_PATH.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            db = SentimentDatabase(db_path=Path(tmp) / "lab_test.db")
            lab = DatasetLabService(db)

            # Add valid pending example
            item = lab.add_pending_example("The new dark mode interface feels crisp and fast.", "Positive")
            self.assertEqual(item["status"], "pending")

            # Duplicate must be rejected
            with self.assertRaises(ValueError):
                lab.add_pending_example("The new dark mode interface feels crisp and fast.", "Positive")

            # Invalid label must be rejected
            with self.assertRaises(ValueError):
                lab.add_pending_example("Another unique comment here.", "Angry")

            # Edit and approve
            edited = lab.edit_pending_example(item["id"], "The new dark mode interface is super smooth.", "Positive")
            self.assertTrue(edited)
            approved_cnt = lab.approve_pending([item["id"]])
            self.assertEqual(approved_cnt, 1)

            summary = lab.get_lab_summary()
            self.assertEqual(summary["approved_count"], 1)
            self.assertFalse(summary["can_retrain"])  # Below minimum 6 approved examples

        # Confirm held-out test split was never modified
        test_hash_after = hashlib.sha256(TEST_SPLIT_PATH.read_bytes()).hexdigest()
        self.assertEqual(test_hash_before, test_hash_after)


if __name__ == "__main__":
    unittest.main()
