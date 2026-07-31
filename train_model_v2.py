import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load cleaned dataset
df = pd.read_csv("data/credit_risk_dataset_cleaned.csv")

# Features that a user can actually provide
features = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_amnt",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length"
]

target = "loan_status"

df = df[features + [target]]

# Encode categorical columns
categorical_cols = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(round(accuracy * 100, 2), "%")

joblib.dump(model, "loan_model_v2.pkl")
joblib.dump(encoders, "encoders_v2.pkl")

print("\nSaved:")
print("loan_model_v2.pkl")
print("encoders_v2.pkl")