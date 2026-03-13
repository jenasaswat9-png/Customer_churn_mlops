import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import os

def preprocess_data(df, save_encoders=True, models_dir="models"):
    """
    Preprocesses the Telco Customer Churn dataset.
    """
    # Drop customerID as it is not useful for prediction
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
        
    # Convert TotalCharges to numeric, coercing errors to NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Fill missing TotalCharges with 0 (since tenure is 0 for these)
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    # Define categorical and numerical columns
    target = 'Churn'
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if target in categorical_cols:
        categorical_cols.remove(target)
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Encode target
    le_target = LabelEncoder()
    df[target] = le_target.fit_transform(df[target])
    
    # One-hot encoding for categorical variables
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Split data
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    if save_encoders:
        os.makedirs(models_dir, exist_ok=True)
        with open(os.path.join(models_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(scaler, f)
        
        # Save column names for prediction
        with open(os.path.join(models_dir, 'columns.pkl'), 'wb') as f:
            pickle.dump(X_train.columns.tolist(), f)
            
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
