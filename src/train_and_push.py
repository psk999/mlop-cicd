import json
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from huggingface_hub import HfApi, create_repo

# --- Configuration ---
HF_USERNAME = "Sunil99"  # <-- Change this to your HF username
REPO_ID = f"{HF_USERNAME}/mlops-lab1-iris-zoo"

# 1. Load and save raw dataset locally
iris = load_iris(as_frame=True)
df = iris.frame
df.to_csv("data/iris.csv", index=False)

X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Model Zoo: train and compare 2 candidate models
models = {
    "logistic_regression": LogisticRegression(max_iter=200),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
best_name, best_model, best_acc = None, None, -1.0

for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = round(acc, 4)
    print(f"[Model Zoo] {name}: accuracy = {acc:.4f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, model, acc

# 3. Save winning model and evaluation metrics locally
joblib.dump(best_model, "models/best_model.joblib")
metrics = {
    "best_model": best_name,
    "best_accuracy": round(best_acc, 4),
    "all_models": results,
}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# 4. Generate a standardized Model Card (README.md)
model_card = f"""---
tags:
- tabular-classification
- scikit-learn
- mlops-lab1
---

# MLOps Lab 1 — Iris Model Zoo

- **Winning Model:** `{best_name}`
- **Test Accuracy:** `{best_acc:.4f}`
- **Candidates Compared:** {results}

## Purpose
Baseline classification model produced in Unit 1 of UCSH-MLO to demonstrate decoupled model versioning with Hugging Face Hub.
"""
with open("models/README.md", "w") as f:
    f.write(model_card)

# 5. Push artifacts to Hugging Face Hub (Model Registry)
create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
api = HfApi()

for local_path, repo_path in [
    ("models/best_model.joblib", "best_model.joblib"),
    ("models/metrics.json", "metrics.json"),
    ("models/README.md", "README.md"),
    ("data/iris.csv", "data/iris.csv"),
]:
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=repo_path,
        repo_id=REPO_ID,
        repo_type="model",
    )

print(f"\nSuccess! View your versioned model at: https://huggingface.co/{REPO_ID}")
