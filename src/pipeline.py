import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib, logging, os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClinicalFeatureEngineer:
    def transform(self, df):
        df = df.copy()
        df['pulse_pressure']     = df['sbp'] - df['dbp']
        df['glucose_hba1c']      = df['glucose'] / df['hba1c'].clip(0.1)
        df['metabolic_syndrome'] = ((df['bmi']>30)&(df['sbp']>130)&(df['glucose']>100)).astype(int)
        df['age_bmi']            = df['age'] * df['bmi']
        df['hypertension_flag']  = ((df['sbp']>=140)|(df['dbp']>=90)).astype(int)
        return df

class HealthcarePipeline:
    def __init__(self, data_path="data/clinical_records.csv", target_col="cardiovascular_risk"):
        self.data_path  = data_path
        self.target_col = target_col
        self.feat_eng   = ClinicalFeatureEngineer()

    def run(self):
        df = pd.read_csv(self.data_path)
        logger.info(f"Loaded {len(df)} records")

        df = self.feat_eng.transform(df)
        X, y = df.drop(columns=[self.target_col]), df[self.target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # Only use SMOTE if enough samples exist
        min_samples = y_train.value_counts().min()
        if min_samples >= 6:
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            logger.info(f"SMOTE applied. New train size: {len(X_train)}")
        else:
            logger.info("Skipping SMOTE — not enough samples. Run utils.py first.")

        # Select only features that exist
        n_features = min(20, X_train.shape[1])

        pipe = Pipeline([
            ('imputer',  KNNImputer(n_neighbors=min(5, len(X_train)-1))),
            ('scaler',   StandardScaler()),
            ('selector', SelectKBest(mutual_info_classif, k=n_features)),
        ])
        X_train = pipe.fit_transform(X_train, y_train)
        X_test  = pipe.transform(X_test)

        os.makedirs("models", exist_ok=True)
        joblib.dump(pipe, "models/preprocessor.pkl")
        logger.info("Preprocessor saved ✅")

        return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    pipeline = HealthcarePipeline()
    X_train, X_test, y_train, y_test = pipeline.run()
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")