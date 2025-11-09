import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random

# ========================= CONFIG =========================

st.set_page_config(page_title="SuperFraud", layout="wide", page_icon= "app/logo.png")

st.title("💳 AI-Powered Credit Card Fraud Detection")
st.caption("Fraud Detection System — with Extended Transaction Features")

# Load model
bundle = joblib.load("models/model.pkl")
model = bundle["model"]
tau = bundle["threshold"]
features = bundle["features"]

# Create tabs
tab1, tab2 = st.tabs(["🔍 Single Transaction", "📂 Batch Upload & Results"])

# =====================================================================
# TAB 1: SINGLE TRANSACTION
# =====================================================================
with tab1:
    st.header("🔍 Single Transaction Risk Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:
        # Dynamic currency symbol
        currency_map = {
            "India": "₹",
            "USA": "$",
            "UK": "£",
            "Germany": "€",
            "Canada": "$",
            "Australia": "A$"
        }
        country = st.selectbox("🌍 Country", list(currency_map.keys()))
        currency_symbol = currency_map[country]

        # Dynamic currency label for amount
        amount = st.number_input(
            f"💰 Transaction Amount ({currency_symbol})",
            min_value=0.0,
            value=1200.0,
            step=100.0
        )

        device = st.selectbox("📱 Device Type", ["Android", "iPhone", "Desktop"])
        card_type = st.selectbox("💳 Card Type", ["Credit", "Debit", "Virtual"])

    with col2:
        hour = st.slider("🕒 Transaction Hour (0–23)", 0, 23, 14)
        merchant_risk = st.select_slider("🏦 Merchant Risk Level", ["Low", "Medium", "High"], value="Medium")
        location_type = st.selectbox("🏙️ Transaction Location Type", ["Domestic", "International"])
        merchant_type = st.selectbox("🛍️ Merchant Type", ["Online", "In-Store", "ATM"])

    with col3:
        customer_age = st.number_input("🧓 Customer Age (Years)", min_value=18, max_value=100, value=35)
        account_age = st.number_input("⏳ Account Age (Months)", min_value=1, max_value=240, value=36)
        ip_risk = st.slider("🌐 IP/Device Risk Score", 1, 100, 45)
        past_frauds = st.number_input("⚠️ Past Fraud Count", min_value=0, max_value=20, value=0)

# TAB 2: BATCH UPLOAD (Smarter Handling)

with tab2:
    st.header("📂 Batch Transaction Scoring")
    st.write("Upload a CSV file of transactions for bulk fraud detection (max 500 MB).")

    uploaded_file = st.file_uploader("📤 Upload CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ File uploaded successfully: {uploaded_file.name}")
        st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

        # ----------------------------------------
        # Smart handling of missing and extra columns
        # ----------------------------------------
        critical_cols = ["Amount", "Time", "V14", "V17", "V10", "V12"]  # based on known importance
        missing_cols = [c for c in features if c not in df.columns]
        extra_cols = [c for c in df.columns if c not in features]

        if missing_cols:
            st.warning(f"⚠️ Missing columns detected: {missing_cols}")
            for col in missing_cols:
                # If critical column missing, fill with mean or median
                if col in critical_cols:
                    fill_value = df[col].median() if col in df.columns else 0.0
                    df[col] = fill_value
                    st.info(f"📊 Filled critical column '{col}' with median value ({fill_value}).")
                else:
                    df[col] = 0.0
                    st.caption(f"Filled non-critical column '{col}' with 0.0 (neutral).")

        if extra_cols:
            st.info(f"ℹ️ Extra columns ignored: {extra_cols}")

        # Reorder columns to match model expectations
        df = df.reindex(columns=features, fill_value=0.0)

        # ----------------------------------------
        # Predictions
        # ----------------------------------------
        probs = model.predict_proba(df[features])[:, 1]
        preds = (probs >= tau).astype(int)
        df["Fraud_Probability"] = probs
        df["Prediction"] = np.where(preds == 1, "Fraud ⚠️", "Legit ✅")

        # ----------------------------------------
        # Display Results
        # ----------------------------------------
        st.subheader("📊 Scored Transactions (Top 30)")
        st.dataframe(df.head(30))

        # Download button
        csv_out = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Scored CSV", csv_out, "fraud_predictions.csv", "text/csv")

        # Fraud summary
        total_frauds = int((preds == 1).sum())
        fraud_rate = (total_frauds / len(df)) * 100
        st.metric("🚨 Fraudulent Transactions", f"{total_frauds}/{len(df)}", f"{fraud_rate:.2f}% Fraud Rate")

        # Visualization
        st.write("---")
        st.subheader("📈 Fraud Probability Distribution")
        st.bar_chart(df["Fraud_Probability"])

    st.caption(
        f"Supports CSV files up to 500 MB • Automatically fills missing columns • Model threshold (τ): {tau:.3f}"
    )
