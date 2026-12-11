"""
OncoScan - Flask backend that loads breast_cancer_model.pkl directly.
Run:  pip install flask joblib scikit-learn pandas
      python app.py        ->  http://localhost:5000
Uses the same ./public website folder as the Node version.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE, "public"), static_url_path="")

# ---- Load the trained pipeline (StandardScaler + LogisticRegression) ----
model = joblib.load(os.path.join(BASE, "breast_cancer_model.pkl"))
scaler = model.named_steps["scaler"]
clf = model.named_steps["clf"]

# model.json only supplies UI info (ranges, samples, metrics)
with open(os.path.join(BASE, "model.json")) as f:
    info = json.load(f)
FEATURES = info["features"]


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/model-info")
def model_info():
    keys = ("features", "min", "max", "median", "samples", "metrics")
    return jsonify({k: info[k] for k in keys})


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    values = data.get("values")
    if (not isinstance(values, list) or len(values) != len(FEATURES)
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v)
                   for v in values)):
        return jsonify(error=f"Send exactly {len(FEATURES)} numeric values."), 400

    row = pd.DataFrame([values], columns=FEATURES)
    p_mal = float(model.predict_proba(row)[0, 1])

    # per-feature contribution = standardised value x coefficient
    z = scaler.transform(row)[0]
    impacts = z * clf.coef_[0]
    order = np.argsort(-np.abs(impacts))[:6]
    top = [{"feature": FEATURES[i], "value": values[i], "impact": float(impacts[i])} for i in order]

    return jsonify(
        label="Malignant" if p_mal >= 0.5 else "Benign",
        pMalignant=p_mal,
        pBenign=1 - p_mal,
        confidence=max(p_mal, 1 - p_mal),
        topFactors=top,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
