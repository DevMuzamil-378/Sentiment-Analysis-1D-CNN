# Sentiment Analysis: How AI Understands Human Emotions in Text

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Architecture](https://img.shields.io/badge/Architecture-1D--CNN-purple)
![Framework](https://img.shields.io/badge/Framework-Flask-black)
![Database](https://img.shields.io/badge/Database-SQLite-blue)
![Tests](https://img.shields.io/badge/Tests-13%20Passed-brightgreen)

**Artificial Intelligence | Natural Language Processing | University of Sargodha**

## Project Overview

This academic AI project explores how artificial intelligence understands human emotions in text using Natural Language Processing and a custom 1D Convolutional Neural Network.

The implemented application, ReviewSense, classifies customer reviews and comments into three sentiment categories:

- Positive
- Negative
- Neutral

## Key Features

- Real-time sentiment classification
- Batch CSV analysis
- Sentiment probabilities and confidence scores
- SQLite prediction history
- Analytics and evaluation dashboard
- Interactive Training Lab
- Live training monitoring
- Model version management
- Offline-capable Python backend
- Standalone browser application

## System Architecture

Text Input → Preprocessing → Tokenization → Padding → Embedding → 1D Convolution → ReLU → Global Max Pooling → Softmax → Sentiment Prediction

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| NumPy | Custom 1D-CNN |
| Flask | Web backend |
| Pandas | Dataset processing |
| Scikit-learn | Model evaluation |
| SQLite | Local database |
| Matplotlib | Training visualizations |
| HTML, CSS, JavaScript | User interface |

## Model Performance

Model V2 training and evaluation results recorded on December 6, 2026.

| Metric | Result |
|---|---:|
| Training accuracy | 100% |
| Best validation accuracy | 98.89% |
| Test accuracy | 100% |
| Macro F1-score | 100% |
| Test samples | 270 |
| Correct predictions | 270 |
| Model parameters | 29,843 |
| Vocabulary size | 442 |
| Completed epochs | 6/18 |
| Automated tests | 13/13 passed |

These results apply to the available project evaluation dataset and do not guarantee equivalent accuracy on real-world text.

### Confusion Matrix

![Confusion Matrix](python_backend/reports/confusion_matrix.png)

### Training Accuracy

![Training Accuracy](python_backend/reports/training_accuracy.png)

### Training Loss

![Training Loss](python_backend/reports/training_loss.png)

## Application Screenshots

### Dashboard
![Dashboard](screenshots/01-dashboard.png)

### Sentiment Analysis
![Sentiment Analysis](screenshots/02-sentiment-analysis.png)

### Batch CSV Analysis
![Batch Analysis](screenshots/03-batch-analysis.png)

### Analytics Dashboard
![Analytics](screenshots/04-analytics.png)

### Model Information
![Model Information](screenshots/05-model-info.png)

### Interactive Training Lab
![Training Lab](screenshots/06-training-lab.png)

## Repository Structure

- `python_backend/` — Python source code, trained models, datasets, reports and tests
- `screenshots/` — Application screenshots
- `docs/` — Final project presentation
- `index.html` — Standalone browser application
- `batch_test_comments.csv` — Sample batch analysis file

## Installation and Setup

Install Python 3.12 and run the following commands in Windows Command Prompt:

```cmd
git clone https://github.com/DevMuzamil-378/Sentiment-Analysis-1D-CNN.git
cd Sentiment-Analysis-1D-CNN/python_backend
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install Flask numpy pandas scikit-learn matplotlib seaborn pytest
python app.py
```

Open http://127.0.0.1:5000 in your browser.

### Model Training

```cmd
python -m training.train_model
```

### Model Evaluation

```cmd
python -m training.evaluate_model
```

### Automated Testing

```cmd
python -m pytest -q
```

## Standalone Application

Open the root-level index.html file in a modern web browser. The standalone application and Python Flask backend are separate execution modes.

## Project Presentation

[Download Final Project Presentation (PPTX)](docs/ReviewSense_Final_Presentation.pptx)

## Limitations and Future Scope

- Sarcasm detection
- Mixed-emotion classification
- Multilingual sentiment analysis
- Roman Urdu and Urdu language support
- Aspect-based sentiment analysis
- Evaluation on larger and more diverse real-world datasets

## Project Team

| Team Members |
|---|
| Muzamil Ahmad |
| Hassan Ali |
| Meerab Eman |
| Abdullah Ajaz |

## Academic Information

- **University:** University of Sargodha
- **Degree:** BS Artificial Intelligence
- **Semester:** 3rd
- **Section:** SS1
- **Course:** Artificial Intelligence
- **Course Code:** CMPC-5207
- **Academic Year:** 2026

---

Developed as an academic Artificial Intelligence project at the University of Sargodha.
