import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# Load dataset
df = pd.read_csv("data/bank_policy_knowledge_base.csv")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create ChromaDB client
client = chromadb.PersistentClient(path="chroma_db")

# Create collection
collection = client.get_or_create_collection(
    name="bank_policies"
)

# Add policies to ChromaDB
for _, row in df.iterrows():

    doc = f"""
    Section: {row['Section']}
    Title: {row['Title']}
    Policy: {row['Policy_Text']}
    """

    embedding = model.encode(doc)

    collection.add(
        ids=[str(row["Policy_ID"])],
        documents=[doc],
        embeddings=[embedding.tolist()],
        metadatas=[{
            "title": row["Title"],
            "section": row["Section"],
            "version": "v1"
        }]
    )

print("Knowledge base created successfully!")
print("Total policies stored:", len(df))