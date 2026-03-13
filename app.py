import streamlit as st
import plotly.graph_objects as go
from src.predict import predict_churn

st.set_page_config(
    page_title="Customer Churn Predictor",
    layout="wide",
    page_icon="📊"
)

st.title("📊 Customer Churn Prediction Dashboard")
st.write("Predict whether a telecom customer is likely to churn.")

st.divider()

col1, col2 = st.columns(2)

with col1:

    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)

    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, value=50.0
    )

    total_charges = st.number_input(
        "Total Charges ($)", min_value=0.0, value=600.0
    )

    senior = st.selectbox("Senior Citizen", [0, 1])

    dependents = st.selectbox("Dependents", ["No", "Yes"])


with col2:

    internet_service = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )

    contract = st.selectbox(
        "Contract Type", ["Month-to-month", "One year", "Two year"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    tech_support = st.selectbox("Tech Support", ["Yes", "No"])

    online_security = st.selectbox("Online Security", ["Yes", "No"])

    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])


st.divider()

if st.button("🚀 Predict Churn"):

    input_data = {
        "SeniorCitizen": senior,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "InternetService": internet_service,
        "Contract": contract,
        "PaymentMethod": payment_method,
        "TechSupport": tech_support,
        "OnlineSecurity": online_security,
        "PaperlessBilling": paperless,
        "Dependents": dependents
    }

    try:

        pred, prob = predict_churn(input_data)

        prob_percent = prob * 100

        st.subheader("Prediction Result")

        colA, colB = st.columns([1,2])

        with colA:

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_percent,
                title={"text": "Churn Probability (%)"},
                gauge={
                    "axis": {"range": [0,100]},
                    "bar": {"color": "red"},
                    "steps":[
                        {"range":[0,30], "color":"green"},
                        {"range":[30,60], "color":"orange"},
                        {"range":[60,100], "color":"red"},
                    ],
                }
            ))

            st.plotly_chart(fig, use_container_width=True)

        with colB:

            if pred == 1:
                st.error(f"⚠ Customer likely to churn\n\nProbability: **{prob_percent:.2f}%**")
            else:
                st.success(f"✅ Customer likely to stay\n\nProbability: **{prob_percent:.2f}%**")

            st.markdown("### Customer Profile")

            st.write(f"Tenure: **{tenure} months**")
            st.write(f"Monthly Charges: **${monthly_charges}**")
            st.write(f"Contract: **{contract}**")
            st.write(f"Internet Service: **{internet_service}**")

    except Exception as e:

        st.error(f"Error making prediction: {str(e)}")