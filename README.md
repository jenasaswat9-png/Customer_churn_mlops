# 📊 Customer Churn Prediction Dashboard (MLOps Project)

An end-to-end **Machine Learning + MLOps project** that predicts whether a telecom customer is likely to churn.

The project demonstrates **industry-standard ML engineering practices**, including:

* Data preprocessing pipelines
* Multiple model training and comparison
* MLflow experiment tracking
* Interactive Streamlit dashboard
* Docker containerization
* Modular Python project structure

---

# 🚀 Project Demo

## Streamlit Dashboard

![Streamlit UI](assets/Main_interface.png)

---

## Prediction Example

![Prediction Result](assets/Prediction_result.png)

---

# 🔬 MLflow Experiment Tracking

## Experiments Overview

![MLflow Experiments](assets/ML_FLOW_EXP_PAGE.png)

---

## Model Runs Comparison

![MLflow Runs](assets/MLFLOW_RUNS.png)

---

## Model Metrics

![MLflow Metrics](assets/ML_FLOW_METRICS.png)

---

# 🧠 Problem Statement

Customer churn is a major problem for telecom companies.

Acquiring a new customer costs significantly more than retaining an existing one.

This project predicts churn using customer attributes such as:

* tenure
* monthly charges
* internet service
* contract type
* payment method
* security services
* support services

The output is a **probability of churn** along with a clear prediction.

---

# ⚙️ Project Architecture

```mermaid
flowchart LR
    A[Customer Dataset] --> B[Data Loader]
    B --> C[Data Preprocessing]
    C --> D[Feature Engineering]
    D --> E[Model Training]

    E --> F[Logistic Regression]
    E --> G[Random Forest]
    E --> H[Gradient Boosting]
    E --> I[XGBoost]

    F --> J[MLflow Tracking]
    G --> J
    H --> J
    I --> J

    J --> K[Best Model Selected]
    K --> L[Saved Pipeline]

    L --> M[Streamlit Dashboard]
    M --> N[User Inputs]
    N --> O[Prediction Engine]
    O --> P[Churn Probability]
```

---

# 🔄 Prediction Pipeline

```mermaid
flowchart TD
    A[User Input - Streamlit UI]
    B[Input Validation]
    C[Feature Formatting]
    D[Load Saved Pipeline]
    E[Preprocessing + Encoding]
    F[Model Prediction]
    G[Churn Probability Output]

    A --> B --> C --> D --> E --> F --> G
```

---

# 📂 Project Structure

```
customer_churn_mlops
│
├── assets
│   ├── Main_interface.png
│   ├── Prediction_result.png
│   ├── ML_FLOW_EXP_PAGE.png
│   ├── MLFLOW_RUNS.png
│   └── ML_FLOW_METRICS.png
│
├── data
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models
│   ├── pipeline.pkl
│   ├── scaler.pkl
│   ├── columns.pkl
│   └── best_model.pkl
│
├── notebooks
│   └── EDA.py
│
├── src
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
│
├── app.py
├── Dockerfile
├── requirements.txt
├── README.md
├── .gitignore
└── .env.example
```

---

# 🛠️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/customer_churn_mlops.git
cd customer_churn_mlops
```

---

Create virtual environment

```bash
python -m venv venv
```

Activate environment

Windows:

```bash
venv\Scripts\activate
```

Mac / Linux:

```bash
source venv/bin/activate
```

---

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🏋️ Train Models

Run training pipeline

```bash
python -m src.train
```

This will:

* preprocess data
* train multiple models
* log metrics to MLflow
* save the best pipeline

---

# 📊 Run MLflow Tracking UI

```bash
mlflow ui
```

Open in browser:

```
http://127.0.0.1:5000
```

You can:

* compare model performance
* inspect metrics
* view model artifacts

---

# 🖥️ Run Streamlit Dashboard

```bash
streamlit run app.py
```

Open:

```
http://localhost:8501
```

The dashboard allows users to:

* input customer information
* get churn probability
* visualize risk using gauge charts

---

# 🐳 Docker Deployment

Build Docker image

```bash
docker build -t churn-mlops .
```

Run container

```bash
docker run -p 8501:8501 churn-mlops
```

Open:

```
http://localhost:8501
```

---

# 📈 Models Trained

The following models are trained and compared:

* Logistic Regression
* Random Forest
* Gradient Boosting
* XGBoost

MLflow automatically tracks:

* accuracy
* precision
* recall
* F1 score
* ROC AUC

---

# 🎯 Features

✔ Modular ML pipeline
✔ Experiment tracking with MLflow
✔ Interactive Streamlit UI
✔ Docker container support
✔ Clean project structure
✔ Real-world dataset

---

# 📚 Dataset

Telco Customer Churn Dataset

Source:

```
IBM Sample Data
```

Contains:

* 7000+ customer records
* demographic attributes
* service usage
* billing information
* churn label

---

# 🔮 Future Improvements

* CI/CD pipeline (GitHub Actions)
* Model registry using MLflow
* Cloud deployment (AWS / GCP)
* Feature store integration
* Real-time prediction API

---

# 👨‍💻 Author

**Saswat Jena**

Machine Learning Enthusiast | AI Engineer

LinkedIn
GitHub

---

# ⭐ If you found this project useful

Please consider **starring the repository**.