
from typing import TypedDict, List, Any, Optional

from langgraph.graph import StateGraph, START, END

from app.multi_hop import multi_hop_retrieval
from app.llm import generate_answer
from app.source_verifier import verify_answer


# ==========================================
# Research State
# ==========================================

class ResearchState(TypedDict):
    question: str
    chunks: List[dict]
    bm25_index: Any

    # Support multiple documents
    document_id: Optional[str]
    document_ids: Optional[List[str]]

    reranked_results: List[dict]
    context: str
    answer: str
    verification_results: List[dict]
    verification_error: str


# ==========================================
# 1. Retrieve Node
# ==========================================

def retrieve_node(state):

    results = multi_hop_retrieval(
        question=state["question"],
        chunks=state["chunks"],
        bm25_index=state["bm25_index"],
        limit=6,
        document_id=state.get("document_id"),
        document_ids=state.get("document_ids")
    )

    return {
        "reranked_results": results
    }


# ==========================================
# 2. Routing
# ==========================================

def route_after_retrieval(state):

    if state["reranked_results"]:
        return "build_context"

    return "end"


# ==========================================
# 3. Build Context Node
# ==========================================

def build_context_node(state):

    results = state["reranked_results"]

    context_parts = []

    for result in results:

        filename = result.get(
            "filename",
            "Unknown document"
        )

        page_number = result.get(
            "page_number",
            "Unknown"
        )

        text = result.get("text", "")

        context_parts.append(
            f"Source: {filename} - Page {page_number}\n{text}"
        )

    context = "\n\n".join(context_parts)

    return {
        "context": context
    }


# ==========================================
# 4. Generate Answer Node
# ==========================================

def generate_answer_node(state):

    answer = generate_answer(
        question=state["question"],
        context=state["context"]
    )

    return {
        "answer": answer
    }


# ==========================================
# 5. Verify Answer Node
# ==========================================

def verify_answer_node(state):

    try:

        verification_data = verify_answer(
            answer=state["answer"],
            retrieved_chunks=state["reranked_results"]
        )

        # Handle dictionary response

        if isinstance(verification_data, dict):

            verification_results = verification_data.get(
                "claims",
                []
            )

        # Handle list response

        elif isinstance(verification_data, list):

            verification_results = verification_data

        else:

            verification_results = []

        return {
            "verification_results": verification_results,
            "verification_error": ""
        }

    except Exception as error:

        return {
            "verification_results": [],
            "verification_error": str(error)
        }


# ==========================================
# 6. Create LangGraph Workflow
# ==========================================

def create_workflow():

    workflow = StateGraph(ResearchState)

    workflow.add_node(
        "retrieve",
        retrieve_node
    )

    workflow.add_node(
        "build_context",
        build_context_node
    )

    workflow.add_node(
        "generate_answer",
        generate_answer_node
    )

    workflow.add_node(
        "verify_answer",
        verify_answer_node
    )

    workflow.add_edge(
        START,
        "retrieve"
    )

    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "build_context": "build_context",
            "end": END
        }
    )

    workflow.add_edge(
        "build_context",
        "generate_answer"
    )

    workflow.add_edge(
        "generate_answer",
        "verify_answer"
    )

    workflow.add_edge(
        "verify_answer",
        END
    )

    return workflow.compile()


# ==========================================
# 7. Run Workflow
# ==========================================

def run_workflow(
    question,
    chunks,
    bm25_index,
    document_id="default",
    document_ids=None
):

    app = create_workflow()

    initial_state = {
        "question": question,
        "chunks": chunks,
        "bm25_index": bm25_index,

        # Multiple documents
        "document_id": document_id,
        "document_ids": document_ids,

        "reranked_results": [],
        "context": "",
        "answer": "",
        "verification_results": [],
        "verification_error": ""
    }

    result = app.invoke(initial_state)

    return result
