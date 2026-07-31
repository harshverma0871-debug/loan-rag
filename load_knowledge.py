import pandas as pd

policy_df = pd.read_csv("data/bank_policy_knowledge_base.csv")

documents = []

for _, row in policy_df.iterrows():

    text = f"""
    Section: {row['Section']}
    Title: {row['Title']}
    Policy: {row['Policy_Text']}
    """

    documents.append(text)

for doc in documents:
    print(doc)
    