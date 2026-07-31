import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("bank_policies")

model = SentenceTransformer("all-MiniLM-L6-v2")

updates = pd.read_csv("data/update1.csv")

for _, row in updates.iterrows():

    policy_id = str(row["Policy_ID"])

    # Remove old version
    try:
        collection.delete(ids=[policy_id])
        print(f"Deleted old policy {policy_id}")
    except:
        pass

    doc = f"""
    Section: {row['Section']}
    Title: {row['Title']}
    Policy: {row['Policy_Text']}
    """

    embedding = model.encode(doc)

    collection.add(
        ids=[policy_id],
        documents=[doc],
        embeddings=[embedding.tolist()],
        metadatas=[{
            "title": row["Title"],
            "section": row["Section"],
            "version": "v2"
        }]
    )

    print(f"Updated policy {policy_id}")