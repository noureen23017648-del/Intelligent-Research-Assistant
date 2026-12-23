from app.chunker import chunk_pages
from app.pdf_processor import extract_text_from_pdf
from app.bm25_search import create_bm25_index
from app.multi_hop import multi_hop_retrieval

# Load PDF
pdf_path = "data/pdfs/Embedded_Sys_Lec1 (1).pdf"

with open(pdf_path, "rb") as file:

    class UploadedPDF:
        def getvalue(self):
            return file.read()

    pages = extract_text_from_pdf(UploadedPDF())


# Create Chunks
chunks = chunk_pages(pages)

print("Total Chunks:", len(chunks))


# Create BM25 Index
bm25_index = create_bm25_index(chunks)


# Complex Question
question = (
    "How do hardware and software work together "
    "and what factors affect their design?"
)


# Multi-Hop Retrieval
results = multi_hop_retrieval(
    question,
    chunks,
    bm25_index,
    limit=3
)


# Display Results
print("\nOriginal Question:")
print(question)

print("\nRetrieved Results:")

for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")
    print("Page:", result["page_number"])
    print("Rerank Score:", result["rerank_score"])
    print("Text:", result["text"])
    print("-" * 50)
