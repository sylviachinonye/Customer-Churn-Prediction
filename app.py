import streamlit as st 
import pandas as pd 
import joblib

model = joblib.load("customer_churn_model.pkl")

st.title("Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave or stay.")

st.header("Enter Customer Details")

tenure = st.number_input(
    "Customer Tenure (Months)",
    min_value=0,
    max_value=100,
    value=12
)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

if st.button("Predict Customer Churn"):
    
    customer_data = pd.DataFrame({
        "tenure": [tenure],
        "Contract": [contract],
        "MonthlyCharges": [monthly_charges]
    })
    
    prediction = model.predict(customer_data)
    probability = model.predict_proba(customer_data)
    
    churn_probability = probability[0][1] * 100
    stay_probability = probability[0][0] * 100
    
    st.write(f"Churn Probability: {churn_probability:.2f}%")
    st.write(f"Stay Probability: {stay_probability:.2f}%")
    
    if prediction[0] == 1: 
        st.error("Customer is likely to CHURN")
    else:
        st.success("Customer is likely to STAY")
        
    st.write(
        f"Churn Probability: {churn_probability:.2f}%"
    )
    
    st.write(
        f"Stay Probability: {stay_probability:.2f}%"
    )