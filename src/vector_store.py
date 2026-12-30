import chromadb


class VectorStore:

    def __init__(self):

        self.client = chromadb.PersistentClient(
            path="./database"
        )

        self.collection = self.client.get_or_create_collection(
            name="research_documents",
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            }
        )

    def add_documents(self, chunks, embeddings):

        ids = [
            f"chunk_{i}"
            for i in range(len(chunks))
        ]

        self.collection.add(
            ids=ids,
            documents=[chunk["text"] for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {"page": chunk["page"]}
                for chunk in chunks
            ]
        )

    def search(self, embedding, top_k=3):

        return self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k
        )

# ChromaDB persists your vectors locally, so you don't need to rebuild the database every time you restart the application.

# For this initial version, we assume each indexing run creates a fresh database. We'll improve duplicate handling and document updates later.