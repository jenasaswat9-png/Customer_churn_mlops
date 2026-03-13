import joblib
import pandas as pd
import os

PIPELINE_PATH = os.path.join("models", "pipeline.pkl")

# Default values for features not in the UI
DEFAULT_FEATURES = {
    "gender": "Male",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "customerID": "0000"
}

def load_pipeline():
    if not os.path.exists(PIPELINE_PATH):
        raise FileNotFoundError(
            "Pipeline not found. Train model first using: python -m src.train"
        )
    return joblib.load(PIPELINE_PATH)

def prepare_input(input_data):
    # Add missing columns with defaults
    for k, v in DEFAULT_FEATURES.items():
        if k not in input_data:
            input_data[k] = v

    df = pd.DataFrame([input_data])

    # Force numeric conversion
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df

def predict_churn(input_data):

    pipeline = load_pipeline()

    df = prepare_input(input_data)

    prob = pipeline.predict_proba(df)[0][1]
    pred = int(prob > 0.5)

    return pred, prob