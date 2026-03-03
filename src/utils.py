import pandas as pd
import numpy as np
import os

def generate_sample_data(n=1000, save=True):
    np.random.seed(42)
    df = pd.DataFrame({
        'age':           np.random.randint(30, 80, n),
        'gender':        np.random.randint(0, 2, n),
        'sbp':           np.random.randint(100, 180, n),
        'dbp':           np.random.randint(60, 110, n),
        'bmi':           np.round(np.random.uniform(18, 45, n), 1),
        'glucose':       np.random.randint(70, 200, n),
        'hba1c':         np.round(np.random.uniform(4.5, 10.0, n), 1),
        'cholesterol':   np.random.randint(150, 350, n),
        'smoking':       np.random.randint(0, 2, n),
        'family_history':np.random.randint(0, 2, n),
        'activity':      np.random.randint(0, 3, n),
        'diabetes':      np.random.randint(0, 2, n),
    })
    df['cardiovascular_risk'] = (
        (df['sbp'] > 140) |
        (df['hba1c'] > 7) |
        (df['smoking'] == 1) |
        (df['diabetes'] == 1)
    ).astype(int)

    if save:
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/clinical_records.csv", index=False)
        print(f"✅ Generated {n} records → data/clinical_records.csv")
        print(f"   Risk: {df['cardiovascular_risk'].sum()} | No Risk: {(df['cardiovascular_risk']==0).sum()}")
    return df

if __name__ == "__main__":
    generate_sample_data(n=1000)