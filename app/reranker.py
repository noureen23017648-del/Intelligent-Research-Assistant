
import streamlit as st
from sentence_transformers import CrossEncoder


# Load the Cross-Encoder model
@st.cache_resource
def load_reranker():

    model = CrossEncoder(
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    )

    return model


def rerank_results(question, hybrid_results, limit=3):
    """
    Re-rank retrieved chunks using a Cross-Encoder.
    """

    if not hybrid_results:
        return []

    # Load the model
    model = load_reranker()

    # Prepare question-document pairs
    pairs = [
        [question, result["text"]]
        for result in hybrid_results
    ]

    # Calculate relevance scores
    scores = model.predict(pairs)

    # Attach scores to results
    ranked_results = []

    for result, score in zip(hybrid_results, scores):

        ranked_results.append({
            **result,
            "rerank_score": float(score)
        })

    # Sort results by relevance score
    ranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked_results[:limit]

import streamlit as st
from sentence_transformers import CrossEncoder


# Load the Cross-Encoder model
@st.cache_resource
def load_reranker():

    model = CrossEncoder(
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    )

    return model


def rerank_results(question, hybrid_results, limit=3):
    """
    Re-rank retrieved chunks using a Cross-Encoder.
    """

    if not hybrid_results:
        return []

    # Load the model
    model = load_reranker()

    # Prepare question-document pairs
    pairs = [
        [question, result["text"]]
        for result in hybrid_results
    ]

    # Calculate relevance scores
    scores = model.predict(pairs)

    # Attach scores to results
    ranked_results = []

    for result, score in zip(hybrid_results, scores):

        ranked_results.append({
            **result,
            "rerank_score": float(score)
        })

    # Sort results by relevance score
    ranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked_results[:limit]
