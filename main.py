from src.pdf_loader import PDFLoader
from src.text_chunker import TextChunker
from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore
from src.llm_service import LLMService
from src.rag_service import RAGService


def main():

    pdf_path = "documents/Zohaib_AI_Engineer.pdf"

    # 1. Load PDF
    loader = PDFLoader()
    documents = loader.load(pdf_path)

    print(f"Pages loaded: {len(documents)}")

    if not documents:
        print("No text extracted from PDF.")
        return

    # 2. Chunk documents
    chunker = TextChunker(
        chunk_size=500,
        overlap=100
    )

    chunks = chunker.split(documents)

    print(f"Chunks created: {len(chunks)}")

    # 3. Generate embeddings
    embedding_service = EmbeddingService()

    embeddings = embedding_service.generate(
        [chunk["text"] for chunk in chunks]
    )

    # 4. Store vectors
    vector_store = VectorStore()

    vector_store.add_documents(chunks, embeddings)

    # 5. Initialize LLM
    llm_service = LLMService()

    # 6. Initialize RAG
    rag = RAGService(
        embedding_service,
        vector_store,
        llm_service
    )

    print("\nRAG Assistant Ready!")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYOU: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            result = rag.ask(question)

            print("\nAI:", result["answer"])

            print("\nSources:")

            for source in result["sources"]:
                print(
                    f"Page {source['page']} "
                    f"(distance: {source['distance']:.4f})"
                )

        except Exception as error:
            print("Application error:", repr(error))


if __name__ == "__main__":
    main()