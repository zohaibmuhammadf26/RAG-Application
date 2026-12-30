class SearchService:

    def __init__(self, embedding_service, vector_store):

        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(self, question: str):

        query_embedding = self.embedding_service.generate(
            [question]
        )[0]

        results = self.vector_store.search(
            query_embedding,
            top_k=3
        )

        return results