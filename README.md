# RAG-Application
Building a Complete RAG Application (Retrieval-Augmented Generation)

application follows this workflow:
1. Upload or load a PDF.
2. Extract its text.
3. Split the text into chunks.
4. Generate embeddings.
5. Store the chunks in ChromaDB.
6. Accept a user question.
7. Retrieve the most relevant chunks.
8. Send the question and retrieved context to an LLM.
9. Generate an answer based on the document.
10. Display the answer with source page references.

# To Run this Application
1. upload any pdf file to document folder.
2. update the name in main.py  pdf_path = "documents/sample.pdf"
3. run command python main.py
