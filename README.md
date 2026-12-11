# OncoScan – Breast Cancer Classifier

Dataset: Wisconsin Diagnostic Breast Cancer (569 samples, 30 features)
Model: StandardScaler + Logistic Regression  |  Test accuracy 96.5%, ROC-AUC 0.996

## Files
- breast-cancer.csv          dataset
- colab_train.py             training code (paste into Google Colab)
- breast_cancer_model.pkl    trained scikit-learn pipeline (load with joblib)
- model.json                 model weights + UI info
- app.py                     Streamlit website
- flask_app.py, public/      Flask website
- server.js, package.json    Node website
- oncoscan_standalone.html   single-file website (just double-click, no server)

## Run (pick ONE)
Streamlit :  pip install -r requirements.txt  ->  streamlit run app.py   (localhost:8501)
Flask     :  pip install flask joblib scikit-learn pandas numpy -> PORT=5001 python flask_app.py (localhost:5001)
Node      :  npm start   (localhost:3000)
Standalone:  open oncoscan_standalone.html in a browser

Educational project only. Not a medical device.
