
# ==========================================
# 1. Generate Unique Result Key
# ==========================================

def get_result_key(result):
    """
    Identify each chunk using its document,
    page number, and text.
    """

    return (
        result.get("document_id"),
        result.get("page_number"),
        result.get("text", "")
    )


# ==========================================
# 2. Reciprocal Rank Fusion
# ==========================================

def reciprocal_rank_fusion(
    semantic_results,
    bm25_results,
    chunks,
    k=60,
    limit=10
):
    """
    Combine Semantic Search and BM25 results
    using Reciprocal Rank Fusion (RRF).
    """

    combined_scores = {}
    result_data = {}

    # --------------------------------------
    # Semantic Search Results from Qdrant
    # --------------------------------------

    for rank, result in enumerate(
        semantic_results,
        start=1
    ):

        payload = result.payload or {}

        item = {
            "text": payload.get("text", ""),
            "page_number": payload.get("page_number"),
            "document_id": payload.get("document_id"),
            "filename": payload.get("filename"),
            "chunk_id": payload.get("chunk_id")
        }

        key = get_result_key(item)

        combined_scores[key] = (
            combined_scores.get(key, 0)
            + 1 / (k + rank)
        )

        result_data[key] = item

    # --------------------------------------
    # BM25 Search Results
    # --------------------------------------

    for rank, result in enumerate(
        bm25_results,
        start=1
    ):

        item = {
            "text": result["text"],
            "page_number": result["page_number"],
            "document_id": result.get("document_id"),
            "filename": result.get("filename"),
            "chunk_id": result.get("chunk_id")
        }

        key = get_result_key(item)

        combined_scores[key] = (
            combined_scores.get(key, 0)
            + 1 / (k + rank)
        )

        # Preserve available metadata
        if key not in result_data:
            result_data[key] = item

        else:
            for field, value in item.items():

                if (
                    result_data[key].get(field) is None
                    and value is not None
                ):
                    result_data[key][field] = value

    # --------------------------------------
    # Sort by Combined RRF Score
    # --------------------------------------

    ranked_keys = sorted(
        combined_scores,
        key=lambda key: combined_scores[key],
        reverse=True
    )

    # --------------------------------------
    # Prepare Final Hybrid Results
    # --------------------------------------

    hybrid_results = []

    for key in ranked_keys[:limit]:

        item = result_data[key].copy()

        item["score"] = combined_scores[key]

        hybrid_results.append(item)

    return hybrid_results
