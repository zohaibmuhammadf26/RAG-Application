class TextChunker:

    def __init__(self, chunk_size=500, overlap=100):

        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, documents: list[dict]) -> list[dict]:

        chunks = []

        for document in documents:

            text = document["text"]

            start = 0

            while start < len(text):

                end = start + self.chunk_size

                chunk_text = text[start:end]

                if chunk_text.strip():

                    chunks.append({
                        "page": document["page"],
                        "text": chunk_text
                    })

                start += self.chunk_size - self.overlap

        return chunks

# Here:
# - Chunk size = 500 characters.
# - Overlap = 100 characters.
# - Each next chunk repeats some text from the previous chunk.
# This is a simple character-based implementation for learning. Later we'll explore token-aware and sentence-aware chunking.