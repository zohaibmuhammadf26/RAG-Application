from sentence_transformers import SentenceTransformer


class EmbeddingService:

    def __init__(self):

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def generate(self, texts: list[str]):

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True
        )

        return embeddings.tolist()


# This model runs locally after its initial download.

# The output is a numerical vector for every text chunk.
# texts = [
#     "Machine learning is a branch of AI.",
#     "Deep learning uses neural networks."
# ]

# embeddings = service.generate(texts)

# print(len(embeddings))
# print(len(embeddings[0]))