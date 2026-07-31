import chromadb

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("bank_policies")

data = collection.get()

print("Total documents:", len(data["ids"]))

for i in range(len(data["ids"])):
    print("\nID:", data["ids"][i])

    if data["metadatas"]:
        print("Metadata:", data["metadatas"][i])

    print("Document:")
    print(data["documents"][i])

    print("-" * 50)