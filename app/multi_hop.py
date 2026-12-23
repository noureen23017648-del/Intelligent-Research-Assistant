
import re

from app.embedder import generate_query_embedding
from app.vector_store import search_chunks
from app.bm25_search import search_bm25
from app.hybrid_search import reciprocal_rank_fusion
from app.reranker import rerank_results


# ==========================================
# 1. Question Decomposition
# ==========================================

def decompose_question(question):

    loop_pattern = (
        r"\bdo\s*-\s*while\b|"
        r"\bdo\s+while\b|"
        r"\bfor\b|"
        r"\bwhile\b"
    )

    loops = re.findall(
        loop_pattern,
        question,
        flags=re.IGNORECASE
    )

    normalized_loops = []

    for loop in loops:

        loop = re.sub(
            r"\s+",
            "-",
            loop.lower()
        )

        if loop not in normalized_loops:
            normalized_loops.append(loop)

    is_comparison = re.search(
        r"\b(difference|compare|comparison)\b",
        question,
        flags=re.IGNORECASE
    )

    if is_comparison and len(normalized_loops) >= 2:

        context_match = re.search(
            r"\bin\s+(.+?)(?:\?|$)",
            question,
            flags=re.IGNORECASE
        )

        context = (
            context_match.group(1).strip()
            if context_match
            else "programming"
        )

        return [
            f"Explain the {loop} loop in {context}, "
            f"including its syntax, condition checking, "
            f"and execution."
            for loop in normalized_loops
        ]

    parts = re.split(
        r"\s+and\s+(?=(?:what|which|how|why|where|when|who|does|do|is|are|can|will)\b)",
        question,
        flags=re.IGNORECASE
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ] or [question]


# ==========================================
# 2. Unique Result Key
# ==========================================

def get_result_key(result):

    return (
        result.get("document_id"),
        result.get("page_number"),
        result.get("text", "")
    )


# ==========================================
# 3. Multi-Query Hybrid Retrieval
# ==========================================

def multi_hop_retrieval(
    question,
    chunks,
    bm25_index,
    limit=3,
    document_id=None,
    document_ids=None
):

    if not chunks:
        return []

    # Select documents

    if document_ids is not None:
        selected_document_ids = list(document_ids)

    elif document_id is not None:
        selected_document_ids = [document_id]

    else:
        selected_document_ids = None

    # Decompose question

    sub_questions = decompose_question(question)

    # Store candidates separately for each sub-question

    all_candidates = {}
    final_results = []
    selected_keys = set()

    # Retrieve for every sub-question

    for sub_question in sub_questions:

        # Query embedding

        query_vector = generate_query_embedding(
            sub_question
        )

        # Semantic retrieval

        semantic_results = search_chunks(
            query_vector=query_vector,
            limit=15,
            document_ids=selected_document_ids
        )

        # BM25 retrieval

        bm25_results = search_bm25(
            bm25=bm25_index,
            chunks=chunks,
            question=sub_question,
            limit=15,
            document_ids=selected_document_ids
        )

        # Hybrid fusion

        hybrid_results = reciprocal_rank_fusion(
            semantic_results,
            bm25_results,
            chunks,
            limit=20
        )

        # Save unique candidates

        for result in hybrid_results:

            key = get_result_key(result)

            if key not in all_candidates:
                all_candidates[key] = result

        # Rerank specifically for this sub-question

        sub_results = rerank_results(
            sub_question,
            hybrid_results,
            limit=2
        )

        # Add relevant unique results

        for result in sub_results:

            key = get_result_key(result)

            if key not in selected_keys:

                result["matched_sub_question"] = sub_question

                final_results.append(result)
                selected_keys.add(key)

    # Fill remaining results

    target_limit = max(
        limit,
        len(sub_questions) * 2
    )

    if len(final_results) < target_limit:

        remaining_candidates = [
            result
            for key, result in all_candidates.items()
            if key not in selected_keys
        ]

        if remaining_candidates:

            additional_results = rerank_results(
                question,
                remaining_candidates,
                limit=target_limit - len(final_results)
            )

            for result in additional_results:

                key = get_result_key(result)

                if key not in selected_keys:

                    final_results.append(result)
                    selected_keys.add(key)

    return final_results[:target_limit]

import re

from app.embedder import generate_query_embedding
from app.vector_store import search_chunks
from app.bm25_search import search_bm25
from app.hybrid_search import reciprocal_rank_fusion
from app.reranker import rerank_results


# ==========================================
# 1. Question Decomposition
# ==========================================

def decompose_question(question):

    loop_pattern = (
        r"\bdo\s*-\s*while\b|"
        r"\bdo\s+while\b|"
        r"\bfor\b|"
        r"\bwhile\b"
    )

    loops = re.findall(
        loop_pattern,
        question,
        flags=re.IGNORECASE
    )

    normalized_loops = []

    for loop in loops:

        loop = re.sub(
            r"\s+",
            "-",
            loop.lower()
        )

        if loop not in normalized_loops:
            normalized_loops.append(loop)

    is_comparison = re.search(
        r"\b(difference|compare|comparison)\b",
        question,
        flags=re.IGNORECASE
    )

    if is_comparison and len(normalized_loops) >= 2:

        context_match = re.search(
            r"\bin\s+(.+?)(?:\?|$)",
            question,
            flags=re.IGNORECASE
        )

        context = (
            context_match.group(1).strip()
            if context_match
            else "programming"
        )

        return [
            f"Explain the {loop} loop in {context}, "
            f"including its syntax, condition checking, "
            f"and execution."
            for loop in normalized_loops
        ]

    parts = re.split(
        r"\s+and\s+(?=(?:what|which|how|why|where|when|who|does|do|is|are|can|will)\b)",
        question,
        flags=re.IGNORECASE
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ] or [question]


# ==========================================
# 2. Unique Result Key
# ==========================================

def get_result_key(result):

    return (
        result.get("document_id"),
        result.get("page_number"),
        result.get("text", "")
    )


# ==========================================
# 3. Multi-Query Hybrid Retrieval
# ==========================================

def multi_hop_retrieval(
    question,
    chunks,
    bm25_index,
    limit=3,
    document_id=None,
    document_ids=None
):

    if not chunks:
        return []

    # Select documents

    if document_ids is not None:
        selected_document_ids = list(document_ids)

    elif document_id is not None:
        selected_document_ids = [document_id]

    else:
        selected_document_ids = None

    # Decompose question

    sub_questions = decompose_question(question)

    # Store candidates separately for each sub-question

    all_candidates = {}
    final_results = []
    selected_keys = set()

    # Retrieve for every sub-question

    for sub_question in sub_questions:

        # Query embedding

        query_vector = generate_query_embedding(
            sub_question
        )

        # Semantic retrieval

        semantic_results = search_chunks(
            query_vector=query_vector,
            limit=15,
            document_ids=selected_document_ids
        )

        # BM25 retrieval

        bm25_results = search_bm25(
            bm25=bm25_index,
            chunks=chunks,
            question=sub_question,
            limit=15,
            document_ids=selected_document_ids
        )

        # Hybrid fusion

        hybrid_results = reciprocal_rank_fusion(
            semantic_results,
            bm25_results,
            chunks,
            limit=20
        )

        # Save unique candidates

        for result in hybrid_results:

            key = get_result_key(result)

            if key not in all_candidates:
                all_candidates[key] = result

        # Rerank specifically for this sub-question

        sub_results = rerank_results(
            sub_question,
            hybrid_results,
            limit=2
        )

        # Add relevant unique results

        for result in sub_results:

            key = get_result_key(result)

            if key not in selected_keys:

                result["matched_sub_question"] = sub_question

                final_results.append(result)
                selected_keys.add(key)

    # Fill remaining results

    target_limit = max(
        limit,
        len(sub_questions) * 2
    )

    if len(final_results) < target_limit:

        remaining_candidates = [
            result
            for key, result in all_candidates.items()
            if key not in selected_keys
        ]

        if remaining_candidates:

            additional_results = rerank_results(
                question,
                remaining_candidates,
                limit=target_limit - len(final_results)
            )

            for result in additional_results:

                key = get_result_key(result)

                if key not in selected_keys:

                    final_results.append(result)
                    selected_keys.add(key)

    return final_results[:target_limit]
