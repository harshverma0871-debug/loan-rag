import pandas as pd
df = pd.read_csv("data/credit_risk_dataset_cleaned.csv")
print("Original Shape:", df.shape)

# Remove duplicates
df = df.drop_duplicates()

# Remove unrealistic ages
df = df[
    (df["person_age"] >= 18) &
    (df["person_age"] <= 80)
]

# Fill missing values
df["person_emp_length"] = df["person_emp_length"].fillna(
    df["person_emp_length"].median()
)

df["loan_int_rate"] = df["loan_int_rate"].fillna(
    df["loan_int_rate"].median()
)

# Remove unrealistic employment lengths
df = df[df["person_emp_length"] <= 50]

print("Cleaned Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv(
    "data/credit_risk_dataset_cleaned.csv",
    index=False
)

print("\nSaved: credit_risk_dataset_cleaned.csv")