"""
Text preprocessing, tokenization, sequence encoding, and padding in Python.

Designed to preserve sentiment-bearing cues—especially negation words
("not", "never", "no", "nor", "neither", "hardly")—and expand contractions
consistently across training and inference.
"""
from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from config import MAX_COMMENT_LENGTH, MAX_SEQ_LEN, MAX_VOCAB_SIZE, MIN_COMMENT_LENGTH

# Common English contractions mapped to expanded forms so negations are preserved
CONTRACTIONS: Dict[str, str] = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "won't": "will not",
    "wouldn't": "would not",
    "can't": "cannot",
    "cannot": "can not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "we're": "we are",
    "you're": "you are",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "nothing's": "nothing is",
    "ain't": "is not",
}

NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "hardly", "barely", "none"}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def validate_comment_text(text: str) -> Tuple[bool, str]:
    """Validate user-submitted comment text."""
    if text is None or not isinstance(text, str):
        return False, "Comment must be a valid text string."
    cleaned_raw = text.strip()
    if not cleaned_raw:
        return False, "Comment cannot be empty."
    if len(cleaned_raw) < MIN_COMMENT_LENGTH:
        return False, f"Comment must be at least {MIN_COMMENT_LENGTH} characters long."
    if len(cleaned_raw) > MAX_COMMENT_LENGTH:
        return False, f"Comment exceeds maximum length of {MAX_COMMENT_LENGTH} characters."
    if not any(ch.isalnum() for ch in cleaned_raw):
        return False, "Comment must contain letters or numbers."
    return True, ""


def clean_text(text: str) -> str:
    """
    Clean raw text without destroying sentiment cues or negation words.

    Steps:
    1. Lowercase and normalize curly apostrophes.
    2. Strip URLs and HTML tags.
    3. Expand contractions (e.g., "didn't" -> "did not") to preserve negations.
    4. Remove special punctuation while keeping alphanumeric tokens.
    5. Collapse repeated whitespace.
    """
    if not isinstance(text, str):
        return ""
    s = text.strip().lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = URL_PATTERN.sub(" ", s)
    s = HTML_TAG_PATTERN.sub(" ", s)

    # Expand contractions word by word
    tokens = s.split()
    expanded: List[str] = []
    for tok in tokens:
        stripped = tok.strip(".,!?;:\"'()[]{}")
        if stripped in CONTRACTIONS:
            expanded.append(CONTRACTIONS[stripped])
        else:
            expanded.append(tok)
    s = " ".join(expanded)

    # Remove remaining punctuation/special characters
    s = NON_ALPHA_PATTERN.sub(" ", s)
    s = WHITESPACE_PATTERN.sub(" ", s).strip()
    return s


def tokenize_text(text: str) -> List[str]:
    """Clean and split text into word tokens while keeping negation words."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split(" ")


class WordTokenizer:
    """
    Deterministic Python word tokenizer with reserved PAD (0) and OOV (1) tokens.
    Compatible with both TensorFlow/Keras and NumPy 1D CNN engines.
    """

    PAD_TOKEN = "<PAD>"
    OOV_TOKEN = "<OOV>"
    PAD_ID = 0
    OOV_ID = 1

    def __init__(self, max_vocab_size: int = MAX_VOCAB_SIZE, max_seq_len: int = MAX_SEQ_LEN):
        self.max_vocab_size = int(max_vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.word_index: Dict[str, int] = {
            self.PAD_TOKEN: self.PAD_ID,
            self.OOV_TOKEN: self.OOV_ID,
        }
        self.index_word: Dict[int, str] = {
            self.PAD_ID: self.PAD_TOKEN,
            self.OOV_ID: self.OOV_TOKEN,
        }
        self.word_counts: Counter = Counter()

    @property
    def vocab_size(self) -> int:
        return len(self.word_index)

    def fit_on_texts(self, texts: Iterable[str]) -> "WordTokenizer":
        """Build vocabulary strictly from training texts to prevent data leakage."""
        self.word_counts = Counter()
        for t in texts:
            tokens = tokenize_text(t)
            self.word_counts.update(tokens)

        self.word_index = {self.PAD_TOKEN: self.PAD_ID, self.OOV_TOKEN: self.OOV_ID}
        self.index_word = {self.PAD_ID: self.PAD_TOKEN, self.OOV_ID: self.OOV_TOKEN}

        limit = max(2, self.max_vocab_size) - 2
        for idx, (word, _) in enumerate(self.word_counts.most_common(limit), start=2):
            self.word_index[word] = idx
            self.index_word[idx] = word
        return self

    def text_to_sequence(self, text: str) -> List[int]:
        """Convert a single comment into a list of integer token IDs."""
        tokens = tokenize_text(text)
        return [self.word_index.get(tok, self.OOV_ID) for tok in tokens]

    def texts_to_padded_sequences(self, texts: Sequence[str]) -> np.ndarray:
        """Convert a batch of texts into a 2D int32 numpy array of shape (N, max_seq_len)."""
        n = len(texts)
        arr = np.zeros((n, self.max_seq_len), dtype=np.int32)
        for i, text in enumerate(texts):
            seq = self.text_to_sequence(text)[: self.max_seq_len]
            if seq:
                arr[i, : len(seq)] = seq
        return arr

    def get_config(self) -> Dict[str, int]:
        return {
            "max_vocab_size": self.max_vocab_size,
            "actual_vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "pad_id": self.PAD_ID,
            "oov_id": self.OOV_ID,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "WordTokenizer":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise ValueError("Loaded tokenizer artifact has an unexpected type.")
        return obj


class SentimentLabelEncoder:
    """Deterministic label encoder mapping Negative=0, Neutral=1, Positive=2."""

    def __init__(self, classes: Sequence[str] = ("Negative", "Neutral", "Positive")):
        self.classes: List[str] = list(classes)
        self.label_to_id: Dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        self.id_to_label: Dict[int, str] = {i: c for i, c in enumerate(self.classes)}

    def encode(self, labels: Sequence[str]) -> np.ndarray:
        out = []
        for lbl in labels:
            key = str(lbl).strip().capitalize()
            if key not in self.label_to_id:
                raise ValueError(f"Unsupported sentiment label: {lbl}")
            out.append(self.label_to_id[key])
        return np.array(out, dtype=np.int32)

    def encode_one_hot(self, labels: Sequence[str]) -> np.ndarray:
        ids = self.encode(labels)
        eye = np.eye(len(self.classes), dtype=np.float32)
        return eye[ids]

    def decode(self, indices: Sequence[int]) -> List[str]:
        return [self.id_to_label[int(i)] for i in indices]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "SentimentLabelEncoder":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise ValueError("Loaded label encoder artifact has an unexpected type.")
        return obj
