import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda(data_path="../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    if not os.path.exists(data_path):
        print("Data not found. Please run data_loader.py first.")
        return
        
    df = pd.read_csv(data_path)
    
    os.makedirs("plots", exist_ok=True)
    
    # 1. Churn Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Churn')
    plt.title('Churn Distribution')
    plt.savefig('plots/churn_distribution.png')
    plt.close()
    
    # 2. Tenure vs Churn
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack', bins=30)
    plt.title('Tenure Distribution by Churn')
    plt.savefig('plots/tenure_vs_churn.png')
    plt.close()
    
    # 3. Monthly Charges vs Churn
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='MonthlyCharges', hue='Churn', multiple='stack', bins=30)
    plt.title('Monthly Charges Distribution by Churn')
    plt.savefig('plots/monthly_charges_vs_churn.png')
    plt.close()
    
    # 4. Correlation Matrix (Numerical features)
    plt.figure(figsize=(8, 6))
    num_df = df.select_dtypes(include=['int64', 'float64'])
    sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Matrix')
    plt.savefig('plots/correlation_matrix.png')
    plt.close()
    
    print("EDA plots saved in notebooks/plots directory.")

if __name__ == "__main__":
    run_eda()
