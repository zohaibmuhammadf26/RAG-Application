from pypdf import PdfReader

class PDFLoader:
    def load(self, file_path: str) -> list[dict]:

        reader = PdfReader(file_path)

        documents = []

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():

                documents.append({
                    "page": page_number + 1,
                    "text": text
                })

        return documents

#     What this does:
# - Opens the PDF.
# - Extracts text from each page.
# - Preserves page numbers.
# - Returns a list of page-level documents.
# Note: Scanned PDFs may require OCR; we'll add that later.