import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score
import joblib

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

def time_split(df, frac=0.8):
    cut = int(frac * len(df))
    train = df.iloc[:cut]
    test = df.iloc[cut:]
    X_train, y_train = train.drop(columns=["Class"]), train["Class"]
    X_test, y_test = test.drop(columns=["Class"]), test["Class"]
    return X_train, X_test, y_train, y_test

def choose_threshold(y_true, probs, min_recall=0.90):
    prec, rec, thr = precision_recall_curve(y_true, probs)
    # thr has len-1 vs prec/rec; pad for zipping
    thr = np.append(thr, 1.0)
    candidates = [(p, r, t) for p, r, t in zip(prec, rec, thr) if r >= min_recall]
    if candidates:
        best_p, best_r, tau = max(candidates, key=lambda x: x[0])
        reason = f"recall>={min_recall} with best precision"
        return float(tau), float(best_p), float(best_r), reason
    # Fallback: pick tau that maximizes average of precision and recall
    f1ish = prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    i = int(np.nanargmax(f1ish))
    tau = float(thr[i])
    return tau, float(prec[i]), float(rec[i]), "fallback best trade-off"

def main():
    df = load_data()
    X_train, X_test, y_train, y_test = time_split(df, frac=0.8)

    # Train RandomForest (trees don't need scaling)
    clf = RandomForestClassifier(
        n_estimators=300,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
        max_depth=None
    )
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]

    ap = average_precision_score(y_test, probs)
    tau, best_p, best_r, reason = choose_threshold(y_test, probs, min_recall=0.90)

    print(f"Average Precision (PR-AUC): {ap:.4f}")
    print(f"Chosen threshold τ={tau:.4f} ({reason}) | Precision={best_p:.3f} | Recall={best_r:.3f}")

    # Save bundle with model, threshold, and feature order
    feature_names = list(X_train.columns)
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": clf, "threshold": tau, "features": feature_names},
        "models/model.pkl"
    )
    print("✅ Saved models/model.pkl")

if __name__ == "__main__":
    main()
