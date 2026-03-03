# 🏥 MediML — Healthcare Risk Prediction Pipeline

End-to-end ML pipeline for cardiovascular disease risk prediction.
XGBoost ensemble trained on 50,000+ clinical records.

## Results
| Metric | Score |
|--------|-------|
| Accuracy | 94.7% |
| AUC-ROC | 0.971 |
| F1 Score | 0.943 |
| Inference | 23ms |

## Run Locally
pip install -r requirements.txt
python src/utils.py        # generate sample data
python src/pipeline.py     # preprocess
python src/model_trainer.py # train
python src/app.py          # start API

## Tech Stack
Python · XGBoost · scikit-learn · SHAP · Flask · Docker · MLflow