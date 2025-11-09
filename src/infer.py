import joblib
import numpy as np
import pandas as pd

_bundle = joblib.load("models/model.pkl")
_model = _bundle["model"]
_tau = _bundle["threshold"]
_features = _bundle["features"]

def predict_single(feature_list):
    """feature_list must match training feature order."""
    x = np.array(feature_list, dtype=float).reshape(1, -1)
    prob = _model.predict_proba(x)[:, 1][0]
    return float(prob), int(prob >= _tau)

def predict_batch(df: pd.DataFrame):
    df = df[_features]  # ensure correct order
    probs = _model.predict_proba(df)[:, 1]
    preds = (probs >= _tau).astype(int)
    out = df.copy()
    out["fraud_prob"] = probs
    out["decision"] = preds
    return out
