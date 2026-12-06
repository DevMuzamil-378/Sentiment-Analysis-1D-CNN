===================================================================
SENTIMENT ANALYSIS 1D CNN PROJECT (ONLINE + OFFLINE UNIFIED PACKAGE)
BS Artificial Intelligence (CMPC-5207) - University of Sargodha
===================================================================

FOLDER STRUCTURE:
1. index.html               -> Standalone Online & Offline Web App (Zero setup!)
                               - Contains all 29,843 trained 1D-CNN weights & 442-word vocabulary.
                               - Works offline by double-clicking index.html in Chrome/Edge.
                               - Works online by uploading index.html to any hosting (like ann-practice.site.je).
2. batch_test_comments.csv  -> Ready-to-use CSV file for Batch CSV Sentiment Analysis demo.
3. python_backend/          -> Complete Python Flask + NumPy + TensorFlow source code, dataset, & SQLite DB.
                               To run the Python server locally:
                                 cd python_backend
                                 py -3.12 -m venv venv
                                 venv\Scripts\activate
                                 pip install -r requirements.txt
                                 python app.py
