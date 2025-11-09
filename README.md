# Credit Card Fraud Detection (Ready-to-Run)

**Stack:** VS Code • Command-line scripts • Random Forest • Streamlit

## Quickstart
```bash
cd fraud-detection
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt

# Train
python src/train.py

# Evaluate
python src/evaluate.py

# Launch Streamlit app
streamlit run app/streamlit_app.py
```

## Data
- Place the full Kaggle dataset at `data/creditcard.csv' .
## Notes
- Uses **time-based split (80/20)** to avoid leakage.
- Saves `models/model.pkl` with:
  - `model` (RandomForestClassifier)
  - `threshold` (operating point τ)
  - `features` (feature order used at inference)

## Notebook
See `notebooks/1_eda_and_training.ipynb` for an interactive walkthrough.

— Generated on 2025-11-09 17:03 UTC
