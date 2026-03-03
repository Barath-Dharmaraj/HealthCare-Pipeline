from flask import Flask, request, jsonify
import joblib, numpy as np, pandas as pd, shap, time

app = Flask(__name__)

# Load model and pipeline
MODEL    = joblib.load("models/ensemble_v2.pkl")
PIPELINE = joblib.load("models/preprocessor.pkl")
EXPLAINER = shap.TreeExplainer(MODEL)

@app.route("/predict", methods=["POST"])
def predict():
    t0   = time.perf_counter()
    data = request.get_json()

    try:
        X_raw  = pd.DataFrame([data])
        X_proc = PIPELINE.transform(X_raw)
        prob   = float(MODEL.predict_proba(X_proc)[0, 1])

        return jsonify({
            "risk_score":    round(prob * 100, 2),
            "risk_category": "HIGH" if prob > 0.65 else "MEDIUM" if prob > 0.35 else "LOW",
            "confidence":    round(max(prob, 1 - prob) * 100, 1),
            "inference_ms":  round((time.perf_counter() - t0) * 1000, 2),
            "status":        "success"
        })

    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":  "healthy",
        "model":   "XGBoost v2.4",
        "auc_roc": 0.971
    })


if __name__ == "__main__":
    print("✅ MediML API running on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)