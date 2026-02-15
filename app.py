import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.title("🏦 Loan Approval Prediction")

# User Inputs
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_emp = st.selectbox("Self Employed", ["Yes", "No"])
income = st.number_input("Applicant Income")
loan_amount = st.number_input("Loan Amount")
loan_term = st.number_input("Loan Term")
credit_history = st.selectbox("Credit History", [1.0, 0.0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Convert input to dataframe
input_data = pd.DataFrame({
    "ApplicantIncome": [income],
    "LoanAmount": [loan_amount],
    "Loan_Amount_Term": [loan_term],
    "Credit_History": [credit_history],
    "Gender_Male": [1 if gender == "Male" else 0],
    "Married_Yes": [1 if married == "Yes" else 0],
    "Education_Not Graduate": [1 if education == "Not Graduate" else 0],
    "Self_Employed_Yes": [1 if self_emp == "Yes" else 0],
    "Property_Area_Semiurban": [1 if property_area == "Semiurban" else 0],
    "Property_Area_Urban": [1 if property_area == "Urban" else 0]
})

# Align columns
input_data = input_data.reindex(columns=columns, fill_value=0)

# Prediction
if st.button("Predict Loan Status"):
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")
