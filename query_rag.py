import chromadb
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("bank_policies")

# User question
query = "What is the minimum income requirement for a loan?"

# Convert question to embedding
query_embedding = model.encode(query)

# Search
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

print("Question:")
print(query)

print("\nRetrieved Documents:")

for doc in results["documents"][0]:
    print("\n----------------")
    print(doc)