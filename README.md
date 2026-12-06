\# Sentiment Analysis: How AI Understands Human Emotions in Text



\## ReviewSense



An offline-capable customer review sentiment analyzer built using Python, a custom NumPy 1D Convolutional Neural Network (1D-CNN), Flask and SQLite.



!\[Python](https://img.shields.io/badge/Python-3.12-blue)

!\[Model](https://img.shields.io/badge/Model-1D--CNN-purple)

!\[Framework](https://img.shields.io/badge/Framework-Flask-black)

!\[Database](https://img.shields.io/badge/Database-SQLite-blue)

!\[Tests](https://img.shields.io/badge/Tests-13%20Passed-brightgreen)



\## Project Overview



ReviewSense is an academic Artificial Intelligence and Natural Language Processing project designed to classify customer reviews into three sentiment categories:



\- Positive

\- Negative

\- Neutral



The system transforms unstructured customer feedback into meaningful sentiment predictions and analytics.



\## Key Features



\- Single comment sentiment analysis

\- Batch CSV sentiment classification

\- Sentiment probabilities and confidence scores

\- Prediction history with SQLite

\- Analytics and evaluation dashboard

\- Interactive Training Lab

\- Live training progress monitoring

\- Model version management

\- Standalone browser-based application

\- Offline-capable Python backend



\## Model Architecture



Text Input → Preprocessing → Tokenization → Padding → Embedding → 1D Convolution → ReLU → Global Max Pooling → Softmax → Sentiment Prediction



\## Technologies Used



| Technology | Purpose |

|---|---|

| Python | Core programming language |

| NumPy | Custom 1D-CNN implementation |

| Flask | Web application backend |

| Pandas | Dataset processing |

| Scikit-learn | Model evaluation |

| SQLite | Prediction history |

| Matplotlib | Evaluation visualizations |

| HTML, CSS, JavaScript | User interface |



\## Model Performance



The following results were recorded during Model V2 training and evaluation on December 6, 2026.



| Metric | Result |

|---|---|

| Training Accuracy | 100% |

| Best Validation Accuracy | 98.89% |

| Test Accuracy | 100% |

| Macro F1-Score | 100% |

| Test Samples | 270 |

| Correct Predictions | 270 |

| Model Parameters | 29,843 |

| Vocabulary Size | 442 |

| Completed Epochs | 6 of 18 |

| Automated Tests | 13/13 Passed |



These results apply to the project's available evaluation dataset and do not guarantee equivalent accuracy on unseen real-world customer reviews.



\## Confusion Matrix



| Actual / Predicted | Negative | Neutral | Positive |

|---|---:|---:|---:|

| Negative | 90 | 0 | 0 |

| Neutral | 0 | 90 | 0 |

| Positive | 0 | 0 | 90 |



\## Training Results



\### Training Accuracy



!\[Training Accuracy](python\_backend/reports/training\_accuracy.png)



\### Training Loss



!\[Training Loss](python\_backend/reports/training\_loss.png)



\## Project Structure



&#x20;   Sentiment-Analysis-1D-CNN/

&#x20;   ├── index.html

&#x20;   ├── batch\_test\_comments.csv

&#x20;   ├── README.md

&#x20;   ├── README\_ONLINE\_OFFLINE.txt

&#x20;   └── python\_backend/

&#x20;       ├── app.py

&#x20;       ├── config.py

&#x20;       ├── requirements.txt

&#x20;       ├── data/

&#x20;       ├── models/

&#x20;       ├── reports/

&#x20;       ├── src/

&#x20;       ├── static/

&#x20;       ├── templates/

&#x20;       ├── tests/

&#x20;       └── training/



\## Installation and Setup



Python 3.12 is recommended for the verified NumPy execution environment.



\### Windows



&#x20;   git clone https://github.com/DevMuzamil-378/Sentiment-Analysis-1D-CNN.git

&#x20;   cd Sentiment-Analysis-1D-CNN/python\_backend

&#x20;   py -3.12 -m venv .venv

&#x20;   .venv\\Scripts\\activate

&#x20;   python -m pip install Flask numpy pandas scikit-learn matplotlib seaborn pytest

&#x20;   python app.py



Open the following address in your browser:



http://127.0.0.1:5000



\## Model Training



To train a new version of the model:



&#x20;   python -m training.train\_model



\## Model Evaluation



&#x20;   python -m training.evaluate\_model



\## Automated Testing



&#x20;   python -m pytest -q



\## Standalone Application



Open the root-level index.html file in a modern web browser.



The standalone browser application and the Python Flask backend are separate execution modes. GitHub Pages does not execute the Python Flask backend.



\## Limitations and Future Scope



\- Sarcasm detection

\- Mixed-emotion classification

\- Multilingual sentiment analysis

\- Roman Urdu and Urdu language support

\- Aspect-based sentiment analysis

\- Evaluation on larger and more diverse real-world datasets



\## Project Team



| Name |

|---|

| Muzamil Ahmad |

| Hassan Ali |

| Meerab Eman |

| Abdullah Ajaz |



\## Academic Information



\- University: University of Sargodha

\- Degree: BS Artificial Intelligence

\- Semester: 3rd

\- Section: SS1

\- Course: Artificial Intelligence

\- Course Code: CMPC-5207

\- Academic Year: 2026



\---



Developed as an academic Artificial Intelligence project at the University of Sargodha.



\## Application Screenshots



\### Dashboard

!\[Dashboard](screenshots/01-dashboard.png)



\### Sentiment Analysis

!\[Sentiment Analysis](screenshots/02-sentiment-analysis.png)



\### Batch CSV Analysis

!\[Batch Analysis](screenshots/03-batch-analysis.png)



\### Analytics Dashboard

!\[Analytics](screenshots/04-analytics.png)



\### Model Information

!\[Model Information](screenshots/05-model-info.png)



\### Interactive Training Lab

!\[Training Lab](screenshots/06-training-lab.png)



\## Project Presentation



\[Download Final Project Presentation (PPTX)](docs/ReviewSense\_Final\_Presentation.pptx)



