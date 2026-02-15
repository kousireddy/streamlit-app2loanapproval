import pandas as pd
import pickle

# Load model & columns
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

print("----- Loan Prediction Test -----")

# Take user input
gender = input("Gender (Male/Female): ")
married = input("Married (Yes/No): ")
education = input("Education (Graduate/Not Graduate): ")
self_emp = input("Self Employed (Yes/No): ")
income = float(input("Applicant Income: "))
loan_amount = float(input("Loan Amount: "))
loan_term = float(input("Loan Term: "))
credit_history = float(input("Credit History (1 or 0): "))
property_area = input("Property Area (Urban/Semiurban/Rural): ")

# Convert input into dataframe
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

# Align columns with training
input_data = input_data.reindex(columns=columns, fill_value=0)

# Prediction
prediction = model.predict(input_data)

print("\nPrediction Result:")
if prediction[0] == 1:
    print("✅ Loan Approved")
else:
    print("❌ Loan Rejected")
