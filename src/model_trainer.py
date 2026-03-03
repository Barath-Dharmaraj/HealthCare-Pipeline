import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import os
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, classification_report
from pipeline import HealthcarePipeline

def train():
    # ── Load & preprocess data ───────────────────────────────
    print("Loading data...")
    pipe = HealthcarePipeline(data_path="data/clinical_records.csv")
    X_train, X_test, y_train, y_test = pipe.run()
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    # ── Train XGBoost ────────────────────────────────────────
    print("\nTraining XGBoost...")
    model = xgb.XGBClassifier(
        max_depth=6,
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=42
    )
    model.fit(X_train, y_train)
    print("XGBoost training complete ✅")

    # ── Evaluate ─────────────────────────────────────────────
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    auc = round(roc_auc_score(y_test, y_proba), 4)
    f1  = round(f1_score(y_test, y_pred), 4)

    print(f"\n=== Results ===")
    print(f"Accuracy : {acc}%")
    print(f"AUC-ROC  : {auc}")
    print(f"F1 Score : {f1}")
    print(classification_report(y_test, y_pred))

    # ── Save model ───────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/ensemble_v2.pkl")
    print("Model saved to models/ensemble_v2.pkl ✅")

    # ── Save metadata ────────────────────────────────────────
    metadata = {
        "model":    "XGBoost Ensemble v2.4",
        "accuracy": acc,
        "auc_roc":  auc,
        "f1_score": f1,
        "features": X_train.shape[1],
        "training_samples": len(X_train)
    }
    with open("models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("Metadata saved to models/model_metadata.json ✅")

if __name__ == "__main__":
    train()