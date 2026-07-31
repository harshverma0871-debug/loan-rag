import chromadb
import ollama
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("bank_policies")

# User question
question = input("Ask a question: ")

# Convert question to embedding
query_embedding = model.encode(question)

# Retrieve relevant documents
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

context = "\n".join(results["documents"][0])

# Prompt for LLM
prompt = f"""
You are a banking loan policy assistant.

Use ONLY the provided context.

Context:
{context}

Question:
{question}

Answer:
"""

# Send to Ollama
response = ollama.chat(
    model="llama3.2",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\nAnswer:")
print(response["message"]["content"])