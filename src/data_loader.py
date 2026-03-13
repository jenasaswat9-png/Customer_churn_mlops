import os
import pandas as pd
import zipfile

def download_data(dataset_name="blastchar/telco-customer-churn", download_path="data"):
    """
    Downloads the dataset from Kaggle.
    Requires Kaggle API credentials (~/.kaggle/kaggle.json).
    """
    os.makedirs(download_path, exist_ok=True)
    
    # Using Kaggle API to download the dataset
    print(f"Downloading dataset {dataset_name}...")
    os.system(f"kaggle datasets download -d {dataset_name} -p {download_path}")
    
    zip_path = os.path.join(download_path, "telco-customer-churn.zip")
    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(download_path)
        print("Dataset downloaded and extracted successfully.")
    else:
        print("Failed to download dataset. Please check Kaggle API credentials.")

def load_data(file_path="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    """
    Loads the dataset into a pandas DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found. Please download the data first.")
    
    df = pd.read_csv(file_path)
    return df

if __name__ == "__main__":
    download_data()
    try:
        df = load_data()
        print(f"Dataset loaded with shape: {df.shape}")
    except Exception as e:
        print(e)
