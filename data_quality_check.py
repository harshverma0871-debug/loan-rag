import pandas as pd

df = pd.read_csv("data/credit_risk_dataset.csv")

print("Dataset Shape:", df.shape)

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nAge Statistics:")
print(df["person_age"].describe())

print("\nTop 10 Ages:")
print(df["person_age"].value_counts().sort_index().tail(10))

print("\nEmployment Length Statistics:")
print(df["person_emp_length"].describe())

print("\nMaximum Income:")
print(df["person_income"].max())

print("\nMaximum Loan Amount:")
print(df["loan_amnt"].max())

import pandas as pd

df = pd.read_csv("data/credit_risk_dataset.csv")

print(
    df[df["person_age"] > 80][
        ["person_age", "person_income", "loan_amnt"]
    ]
)