# ============================================================
# Breast Cancer Classifier - Google Colab (copy & paste whole cell)
# Produces: breast_cancer_model.pkl  (+ model.json for the website)
# ============================================================
import json, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

# ---- 1. Load the CSV (Colab: upload when prompted) ----------
try:
    from google.colab import files
    print("Upload breast-cancer.csv ...")
    uploaded = files.upload()
    CSV_PATH = list(uploaded.keys())[0]
except ImportError:                      # running locally
    CSV_PATH = "breast-cancer.csv"

df = pd.read_csv(CSV_PATH)
print("Shape:", df.shape, "| Missing values:", int(df.isna().sum().sum()))

# ---- 2. Prepare features / target ---------------------------
X = df.drop(columns=["id", "diagnosis"])
y = (df["diagnosis"] == "M").astype(int)          # 1 = Malignant, 0 = Benign
print("Benign:", int((y == 0).sum()), "| Malignant:", int((y == 1).sum()))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ---- 3. Build + train the pipeline --------------------------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])
cv = cross_val_score(model, X_train, y_train, cv=5).mean()
model.fit(X_train, y_train)
print(f"\n5-fold CV accuracy: {cv:.4f}")

# ---- 4. Evaluate --------------------------------------------
pred  = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
metrics = {
    "accuracy":  accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall":    recall_score(y_test, pred),
    "f1":        f1_score(y_test, pred),
    "roc_auc":   roc_auc_score(y_test, proba),
    "cv_accuracy": cv,
    "train_size": len(X_train),
    "test_size":  len(X_test),
}
for k, v in metrics.items():
    print(f"{k:12s}: {v:.4f}" if isinstance(v, float) else f"{k:12s}: {v}")
print("\nConfusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y_test, pred))
print("\n", classification_report(y_test, pred, target_names=["Benign", "Malignant"]))

# ---- 5. Save the .pkl (final model trained on ALL data) -----
model.fit(X, y)
joblib.dump(model, "breast_cancer_model.pkl")
print("Saved: breast_cancer_model.pkl")

# ---- 6. Export weights as JSON (used by the Node website) ---
sc, clf = model.named_steps["scaler"], model.named_steps["clf"]
sample_m = X[y == 1].median().round(5).to_dict()
sample_b = X[y == 0].median().round(5).to_dict()
export = {
    "features": list(X.columns),
    "mean": sc.mean_.tolist(),
    "scale": sc.scale_.tolist(),
    "coef": clf.coef_[0].tolist(),
    "intercept": float(clf.intercept_[0]),
    "min": X.min().round(5).tolist(),
    "max": X.max().round(5).tolist(),
    "median": X.median().round(5).tolist(),
    "samples": {"malignant": sample_m, "benign": sample_b},
    "metrics": metrics,
}
with open("model.json", "w") as f:
    json.dump(export, f)
print("Saved: model.json")

# ---- 7. Quick prediction demo -------------------------------
row = X.iloc[[0]]
p = model.predict_proba(row)[0, 1]
print(f"\nDemo -> row 0 malignant probability: {p:.3f} "
      f"({'Malignant' if p >= .5 else 'Benign'})")

# ---- 8. Download files (Colab only) -------------------------
try:
    files.download("breast_cancer_model.pkl")
    files.download("model.json")
except NameError:
    pass

# ---- How to load the pkl later ------------------------------
# import joblib; m = joblib.load("breast_cancer_model.pkl")
# m.predict(new_dataframe_with_same_30_columns)
