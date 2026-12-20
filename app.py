from flask import Flask, request, jsonify, render_template
from huggingface_hub import hf_hub_download
import joblib
import numpy as np

# 1. Initialize Flask app
app = Flask(__name__)

# 2. Pull the trained model directly from Hugging Face Hub (Model Registry)
REPO_ID = "Sunil99/mlops-lab1-iris-zoo"
MODEL_FILENAME = "best_model.joblib"

print(f"Downloading {MODEL_FILENAME} from {REPO_ID}...")
model_path = hf_hub_download(repo_id=REPO_ID, filename=MODEL_FILENAME)
model = joblib.load(model_path)
print("Model loaded successfully!")

CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]


# 3. Health-check endpoint (used later by Docker & Kubernetes)
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_repo": REPO_ID}), 200


# 4. Web UI route (browser form)
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        features = [
            float(request.form["sepal_length"]),
            float(request.form["sepal_width"]),
            float(request.form["petal_length"]),
            float(request.form["petal_width"]),
        ]
        pred_idx = model.predict(np.array([features]))[0]
        prediction = CLASS_NAMES[int(pred_idx)]
    return render_template("index.html", prediction=prediction)


# 5. REST API endpoint (for other apps / curl / pytest)
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    features = data.get("features")
    if not features or len(features) != 4:
        return jsonify({"error": "Provide a list of 4 numeric 'features'."}), 400
    pred_idx = int(model.predict(np.array([features]))[0])
    return jsonify({
        "prediction_index": pred_idx,
        "prediction_label": CLASS_NAMES[pred_idx],
    }), 200


if __name__ == "__main__":
    # 0.0.0.0 makes it accessible inside Docker containers later
    app.run(host="0.0.0.0", port=5000, debug=True)
