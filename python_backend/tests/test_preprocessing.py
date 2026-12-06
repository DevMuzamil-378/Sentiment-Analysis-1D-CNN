"""Automated tests for text preprocessing, negation preservation, and tokenization."""
import unittest
from src.preprocessing import (
    SentimentLabelEncoder,
    WordTokenizer,
    clean_text,
    tokenize_text,
    validate_comment_text,
)


class TestPreprocessing(unittest.TestCase):
    def test_contraction_and_negation_preservation(self):
        cleaned = clean_text("I didn't like it! It wasn't good, never again.")
        self.assertIn("did not", cleaned)
        self.assertIn("was not", cleaned)
        self.assertIn("never", cleaned)

    def test_validation_rejects_empty_and_overlong(self):
        ok_empty, _ = validate_comment_text("   ")
        self.assertFalse(ok_empty)
        ok_long, _ = validate_comment_text("a" * 1200)
        self.assertFalse(ok_long)
        ok_punct, _ = validate_comment_text("!!!")
        self.assertFalse(ok_punct)
        ok_valid, _ = validate_comment_text("Great product!")
        self.assertTrue(ok_valid)

    def test_tokenizer_padding_and_oov(self):
        tok = WordTokenizer(max_vocab_size=20, max_seq_len=6)
        tok.fit_on_texts(["great service", "terrible product"])
        arr = tok.texts_to_padded_sequences(["great unknownword"])
        self.assertEqual(arr.shape, (1, 6))
        self.assertNotEqual(arr[0, 0], 0)
        self.assertEqual(arr[0, 1], WordTokenizer.OOV_ID)
        self.assertEqual(arr[0, 5], WordTokenizer.PAD_ID)

    def test_label_encoder_roundtrip(self):
        enc = SentimentLabelEncoder()
        ids = enc.encode(["Negative", "Neutral", "Positive"])
        self.assertEqual(ids.tolist(), [0, 1, 2])
        self.assertEqual(enc.decode(ids), ["Negative", "Neutral", "Positive"])


if __name__ == "__main__":
    unittest.main()
