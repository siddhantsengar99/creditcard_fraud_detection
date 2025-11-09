import os
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

DATA_PRIMARY = "data/creditcard.csv"
DATA_FALLBACK = "data/creditcard_2023.csv"


def load_data():
    """Load and combine primary + fallback datasets if both exist."""
    df_list = []

    if os.path.exists(DATA_PRIMARY):
        print("✅ Found primary dataset:", DATA_PRIMARY)
        df_primary = pd.read_csv(DATA_PRIMARY)
        df_list.append(df_primary)
    else:
        print("⚠️ Primary dataset not found.")

    if os.path.exists(DATA_FALLBACK):
        print("✅ Found fallback dataset:", DATA_FALLBACK)
        df_fallback = pd.read_csv(DATA_FALLBACK)
        df_list.append(df_fallback)
    else:
        print("⚠️ Fallback dataset not found.")

    if not df_list:
        raise FileNotFoundError("❌ No dataset found in data/ folder.")

    # Combine all datasets
    df = pd.concat(df_list, ignore_index=True)
    df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)

    print(f"📊 Combined dataset shape: {df.shape}")
    print(f"🧩 Fraud count: {df['Class'].sum()} / {len(df)} ({df['Class'].mean()*100:.4f}%)")
    return df

def main():
    bundle = joblib.load("models/model.pkl")
    model = bundle["model"]
    tau = bundle["threshold"]
    features = bundle["features"]

    df = load_data()
    cut = int(0.8 * len(df))
    test = df.iloc[cut:]
    X_test = test[features]
    y_test = test["Class"]

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= tau).astype(int)

    ap = average_precision_score(y_test, probs)
    print(f"PR-AUC (Average Precision): {ap:.4f}")
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, digits=4))

if __name__ == "__main__":
    main()
