"""Central configuration for the Sentiment Analysis 1D CNN application."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Directories
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
VERSIONS_DIR = MODELS_DIR / "versions"
REPORTS_DIR = BASE_DIR / "reports"
STATIC_DIR = BASE_DIR / "static"
CHARTS_DIR = STATIC_DIR / "charts"
IMAGES_DIR = STATIC_DIR / "images"
TEMPLATES_DIR = BASE_DIR / "templates"
UPLOAD_DIR = DATA_DIR / "uploads"

# Data files
ORIGINAL_DATASET_PATH = DATA_DIR / "original_dataset.csv"
PROCESSED_DATASET_PATH = DATA_DIR / "processed_dataset.csv"
TRAIN_SPLIT_PATH = DATA_DIR / "train_split.csv"
VAL_SPLIT_PATH = DATA_DIR / "val_split.csv"
TEST_SPLIT_PATH = DATA_DIR / "test_split.csv"
SUPPLEMENTAL_EXAMPLES_PATH = DATA_DIR / "supplemental_user_examples.csv"

# Model & artifact files
ACTIVE_MODEL_META_PATH = MODELS_DIR / "active_model.json"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
TRAINING_STATUS_PATH = REPORTS_DIR / "live_training_status.json"
TRAINING_HISTORY_PATH = REPORTS_DIR / "training_history.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.json"
DATASET_REPORT_PATH = REPORTS_DIR / "dataset_report.json"
BASELINE_REPORT_PATH = REPORTS_DIR / "baseline_report.json"

# Database
DATABASE_PATH = DATA_DIR / "sentiment_app.db"

# Sentiment classes (fixed canonical order)
SENTIMENT_CLASSES = ["Negative", "Neutral", "Positive"]

# Model hyperparameters (CPU-friendly defaults for university laptops)
RANDOM_SEED = 42
MAX_VOCAB_SIZE = 5000
MAX_SEQ_LEN = 40
EMBEDDING_DIM = 48
CONV_FILTERS = 48
KERNEL_SIZE = 3
DENSE_UNITS = 32
DROPOUT_RATE = 0.35
DEFAULT_EPOCHS = 18
MAX_ALLOWED_EPOCHS = 30
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 0.005
EARLY_STOPPING_PATIENCE = 4

# Input & safety limits
MAX_COMMENT_LENGTH = 1000
MIN_COMMENT_LENGTH = 2
MAX_CSV_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_BATCH_ROWS = 2000
MIN_APPROVED_EXAMPLES_FOR_RETRAIN = 6

# Flask settings
SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32).hex()
HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLASK_PORT", "5000"))

# Demo examples required by project specification
DEMO_EXAMPLES = [
    {
        "expected": "Positive",
        "text": "I really enjoyed the service. Everything was excellent.",
    },
    {
        "expected": "Negative",
        "text": "The product is terrible. I am very disappointed.",
    },
    {
        "expected": "Neutral",
        "text": "The package arrived yesterday. It contains two items.",
    },
]


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for d in [
        DATA_DIR,
        MODELS_DIR,
        VERSIONS_DIR,
        REPORTS_DIR,
        CHARTS_DIR,
        IMAGES_DIR,
        UPLOAD_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
