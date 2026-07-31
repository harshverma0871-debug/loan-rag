import chromadb

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("bank_policies")

data = collection.get()

for i in range(len(data["ids"])):
    print("ID:", data["ids"][i])
    print(data["documents"][i])
    print("-" * 50)