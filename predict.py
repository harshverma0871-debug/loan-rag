import joblib
import pandas as pd

# Load model and encoders
model = joblib.load("loan_model_v2.pkl")
encoders = joblib.load("encoders_v2.pkl")

# Sample applicant
df = pd.DataFrame({
    "person_age": [30],
    "person_income": [50000],
    "person_home_ownership": ["RENT"],
    "person_emp_length": [5],
    "loan_intent": ["PERSONAL"],
    "loan_amnt": [10000],
    "cb_person_default_on_file": ["N"],
    "cb_person_cred_hist_length": [5]
})

# Encode categorical columns
for col in encoders:
    df[col] = encoders[col].transform(df[col])

# Predict
prediction = model.predict(df)[0]

if prediction == 0:
    print("Loan Approved")
else:
    print("Loan Rejected")