
from rank_bm25 import BM25Okapi
import re


# ==========================================
# 1. Text Tokenization
# ==========================================

def tokenize(text):
    """
    Convert text into lowercase words.
    """

    return re.findall(r"\b\w+\b", text.lower())


# ==========================================
# 2. Create BM25 Index
# ==========================================

def create_bm25_index(chunks):
    """
    Create one BM25 index from chunks
    belonging to one or multiple PDF documents.
    """

    if not chunks:
        return None

    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    return bm25


# ==========================================
# 3. Search Using BM25
# ==========================================

def search_bm25(
    bm25,
    chunks,
    question,
    limit=3,
    document_ids=None
):
    """
    Search for relevant chunks using BM25.

    Supports:
    - One PDF document.
    - Multiple PDF documents.
    - All chunks in the shared BM25 index.
    """

    if bm25 is None or not chunks:
        return []

    tokenized_question = tokenize(question)

    if not tokenized_question:
        return []

    scores = bm25.get_scores(tokenized_question)

    ranked_indices = scores.argsort()[::-1]

    results = []

    selected_document_ids = (
        set(document_ids)
        if document_ids is not None
        else None
    )

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        chunk = chunks[index]

        # Filter results by selected PDF documents
        if selected_document_ids is not None:

            if chunk.get("document_id") not in selected_document_ids:
                continue

        results.append({

            "text": chunk["text"],

            "page_number": chunk["page_number"],

            "document_id": chunk.get("document_id"),

            "filename": chunk.get(
                "filename",
                "unknown.pdf"
            ),

            "score": float(scores[index])

        })

        if len(results) >= limit:
            break

    return results
