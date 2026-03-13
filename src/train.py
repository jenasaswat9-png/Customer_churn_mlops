# src/train.py
import os
import pandas as pd
import joblib
import mlflow
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

from src.data_loader import load_data  


def train():
    print("Loading data...")
    df = load_data()

    # Ensure target is numeric 0/1
    if df["Churn"].dtype == object:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    # Detect numeric vs categorical columns
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    # treat bool/object as categorical
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    print(f"Numeric cols ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical cols ({len(categorical_cols)}): {categorical_cols}")

    # Preprocessing pipeline
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    # Full pipeline: preprocessing + classifier
    pipe = Pipeline(
        steps=[
            ("preproc", preprocessor),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Fitting pipeline...")
    pipe.fit(X_train, y_train)

    # Evaluate
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"Validation Accuracy: {acc:.4f}")
    print(f"Validation AUC: {auc:.4f}")

    # log with MLflow (optional)
    with mlflow.start_run():
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("auc", auc)
        # use `name` not `artifact_path` (mlflow deprecation)
        mlflow.sklearn.log_model(pipe, name="model_pipeline")

    # Save pipeline artifact
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, "models/pipeline.pkl")
    print("Saved pipeline to models/pipeline.pkl")


if __name__ == "__main__":
    train()