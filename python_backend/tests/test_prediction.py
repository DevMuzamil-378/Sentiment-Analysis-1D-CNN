"""Automated tests for 1D CNN model loading, single prediction, and batch CSV prediction."""
import unittest
import pandas as pd

from config import DEMO_EXAMPLES
from src.sentiment_predictor import SentimentPredictor


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = SentimentPredictor()

    def test_model_loads_cleanly(self):
        self.assertTrue(self.predictor.is_ready, self.predictor.status_message)
        self.assertIsNotNone(self.predictor.active_metadata)

    def test_demo_examples_three_classes(self):
        for ex in DEMO_EXAMPLES:
            res = self.predictor.predict_single(ex["text"])
            self.assertEqual(res["predicted_sentiment"], ex["expected"])
            prob_sum = res["prob_positive"] + res["prob_negative"] + res["prob_neutral"]
            self.assertAlmostEqual(prob_sum, 100.0, delta=0.2)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.predictor.predict_single("")
        with self.assertRaises(ValueError):
            self.predictor.predict_single("x" * 1500)

    def test_batch_csv_dataframe_prediction(self):
        df = pd.DataFrame({"comment": [ex["text"] for ex in DEMO_EXAMPLES] + [""]})
        out_df, summary = self.predictor.predict_batch_dataframe(df, "comment")
        self.assertEqual(summary["processed_rows"], 3)
        self.assertEqual(summary["skipped_invalid_rows"], 1)
        self.assertEqual(len(out_df), 3)


if __name__ == "__main__":
    unittest.main()
