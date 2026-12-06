# Sentiment Analysis: How AI Understands Human Emotions in Text (1D CNN)

**Course:** Artificial Intelligence (CMPC-5207) — BS Artificial Intelligence, 3rd Semester (Section SS1)  
**Department:** Department of Computer Science, University of Sargodha  
**Project Supervisor:** Ma'am Rawaish Talat

## Overview
A complete, modular Python web application that classifies human-written comments into **Positive**, **Negative**, and **Neutral** sentiments using a genuinely trained **1D Convolutional Neural Network (1D CNN)**.

- **Python-Only Backend:** Flask routes, JSON APIs, text preprocessing, tokenization, 1D CNN training/inference, SQLite prediction history, CSV batch processing, and background live training all execute strictly in Python.
- **Frontend:** HTML5 + CSS3 + frontend-only vanilla JavaScript (used solely for UI interactions, status polling, and chart rendering from backend-provided data).
- **Two Mandatory Live-Training Features:**
  1. **Live Model Training Dashboard (`/training-monitor`):** Launches a genuine background 1D CNN training run and streams real epoch/batch accuracy & loss callbacks.
  2. **Interactive Sentiment Training Lab (`/training-lab`):** Lets users add explicitly human-labeled examples, review/edit/approve them into a separate supplemental dataset (`data/supplemental_user_examples.csv`), and trigger versioned retraining without ever touching the held-out test set.

## Exact Setup & Execution Commands

```bash
# 1. Create and activate a Python virtual environment (Python 3.10+ recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 2. Install Python dependencies (Flask, TensorFlow/Keras, Pandas, Scikit-learn, Matplotlib, Seaborn, Pytest)
pip install -r requirements.txt

# 3. Prepare dataset (cleans, deduplicates, creates stratified 70/15/15 train/val/test splits)
python training/prepare_dataset.py

# 4. Train the 1D CNN model (saves versioned artifacts under models/versions/v1/ and promotes active model)
python training/train_model.py

# 5. Evaluate the active 1D CNN on the untouched held-out test set & generate confusion matrix
python training/evaluate_model.py

# 6. Run the TF-IDF + Logistic Regression baseline comparison on identical splits
python training/baseline_model.py

# 7. Run automated tests
pytest -v
# (or without pytest: python -m unittest discover -s tests -v)

# 8. Launch the Python Flask web application
python app.py
# Open http://127.0.0.1:5000 in your browser
```

## Dual-Engine Note (TensorFlow/Keras Primary + Offline NumPy Fallback)
- When `tensorflow` is installed via `pip install -r requirements.txt`, `training/cnn_engine.py` automatically builds and trains the full **TensorFlow/Keras 1D CNN** (`Input -> Embedding -> Conv1D(ReLU) -> MaxPooling1D -> Conv1D(ReLU) -> GlobalMaxPooling1D -> Dense(ReLU) -> Dropout -> Dense(3, Softmax)`).
- In offline environments without TensorFlow, `training/cnn_engine.py` transparently falls back to a genuine trainable **NumPy 1D CNN** with analytical backpropagation and Adam optimization so the project still trains, evaluates, and runs end-to-end.

## Dataset Source & Limitations
- Because internet access was unavailable during initial packaging, `data/original_dataset.csv` contains a clearly documented **offline fallback multi-domain sentiment dataset** (1,800 clean balanced comments: 600 Positive, 600 Negative, 600 Neutral).
- **Limitations:** Structured multi-domain phrasing yields high accuracy on clean splits and underrepresents noisy social-media slang, typos, and sarcasm. To train on a public real-world corpus (e.g., Kaggle Twitter US Airline Sentiment or Financial PhraseBank), place a CSV with `text,sentiment` columns at `data/original_dataset.csv` and re-run `prepare_dataset.py`, `train_model.py`, and `evaluate_model.py`.

## Live Viva Demonstration Procedure
1. Open **Home Dashboard (`/`)** to show active model version (`v1`), SQLite counts, and real evaluation summary.
2. Open **Analyze Comment (`/analyze`)** and click each of the 3 required demonstration examples (Positive, Negative, Neutral), plus a custom comment with negation (e.g., *"The service was not good at all"*).
3. Open **Batch CSV (`/batch`)**, upload a sample CSV, inspect row predictions, and download the output CSV.
4. Open **Prediction History (`/history`)** and **Analytics (`/analytics`)** to show SQLite persistence, training curves, and the untouched test confusion matrix.
5. Open **Interactive Training Lab (`/training-lab`)**, add 6 balanced human-labeled examples, approve them, and click **Start Retraining**.
6. Watch real epoch accuracy/loss callbacks stream live on **Live Model Training (`/training-monitor`)** and verify the newly created model version (`v2`) in the version table.
