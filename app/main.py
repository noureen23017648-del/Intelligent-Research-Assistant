import hashlib
from io import BytesIO

import streamlit as st

from app.pdf_processor import extract_text_from_pdf
from app.chunker import chunk_pages
from app.embedder import generate_embeddings
from app.vector_store import store_chunks
from app.bm25_search import create_bm25_index, search_bm25
from app.multi_hop import decompose_question
from app.workflow import run_workflow


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Intelligent Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Intelligent Research & Knowledge Assistant")

st.write(
    "Upload multiple PDF documents, ask questions, "
    "and receive answers supported by document sources."
)


# ==========================================
# 2. Initialize Session State
# ==========================================

if "processed_documents" not in st.session_state:
    st.session_state.processed_documents = {}

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "bm25_index" not in st.session_state:
    st.session_state.bm25_index = None

if "document_ids" not in st.session_state:
    st.session_state.document_ids = []


# ==========================================
# 3. PDF Upload
# ==========================================

st.header("1. Upload Your PDF Documents")

uploaded_files = st.file_uploader(
    "Choose one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================
# 4. Process Multiple PDFs
# ==========================================

if uploaded_files:

    st.write("### Selected Documents")

    for uploaded_file in uploaded_files:
        st.write(f"📄 {uploaded_file.name}")

    if st.button("Process All PDFs", type="primary"):

        try:

            processed_count = 0

            progress_bar = st.progress(0)
            status_text = st.empty()

            total_files = len(uploaded_files)

            for file_index, uploaded_file in enumerate(uploaded_files):

                file_bytes = uploaded_file.getvalue()

                document_id = hashlib.sha256(
                    file_bytes
                ).hexdigest()[:20]

                if document_id in st.session_state.processed_documents:

                    status_text.info(
                        f"Already processed: {uploaded_file.name}"
                    )

                    progress_bar.progress(
                        (file_index + 1) / total_files
                    )

                    continue

                status_text.write(
                    f"Processing {uploaded_file.name}..."
                )

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    # Step 1: Extract PDF Text

                    pages = extract_text_from_pdf(
                        BytesIO(file_bytes)
                    )

                    if not pages:
                        raise ValueError(
                            f"No pages extracted from {uploaded_file.name}"
                        )

                    # Step 2: Chunking

                    chunks = chunk_pages(pages)

                    if not chunks:
                        raise ValueError(
                            f"No text chunks generated from {uploaded_file.name}"
                        )

                    # Add document information

                    for chunk in chunks:
                        chunk["document_id"] = document_id
                        chunk["filename"] = uploaded_file.name

                    # Step 3: Generate Embeddings

                    embeddings = generate_embeddings(chunks)

                    # Step 4: Store in Qdrant

                    stored_count = store_chunks(
                        chunks=chunks,
                        embeddings=embeddings,
                        document_id=document_id,
                        filename=uploaded_file.name
                    )

                    # Step 5: Save Document Information

                    st.session_state.processed_documents[
                        document_id
                    ] = {
                        "filename": uploaded_file.name,
                        "pages": pages,
                        "chunks": chunks,
                        "stored_count": stored_count
                    }

                    processed_count += 1

                progress_bar.progress(
                    (file_index + 1) / total_files
                )

            # Combine Chunks from All Documents

            all_chunks = []
            all_document_ids = []

            for document_id, document_data in (
                st.session_state.processed_documents.items()
            ):

                all_chunks.extend(
                    document_data["chunks"]
                )

                all_document_ids.append(document_id)

            st.session_state.chunks = all_chunks
            st.session_state.document_ids = all_document_ids

            # Create Combined BM25 Index

            st.session_state.bm25_index = create_bm25_index(
                all_chunks
            )

            status_text.success(
                f"Processing completed! "
                f"{processed_count} new document(s) processed."
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )


# ==========================================
# 5. Display Processing Results
# ==========================================

if st.session_state.processed_documents:

    st.divider()

    st.header("2. Processing Results")

    documents = st.session_state.processed_documents

    total_pages = sum(
        len(data["pages"])
        for data in documents.values()
    )

    total_chunks = len(st.session_state.chunks)

    total_stored = sum(
        data["stored_count"]
        for data in documents.values()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Documents", len(documents))
    col2.metric("Total Pages", total_pages)
    col3.metric("Total Chunks", total_chunks)
    col4.metric("Stored Chunks", total_stored)

    st.write("### Processed Documents")

    for document_id, document_data in documents.items():

        filename = document_data["filename"]

        with st.expander(f"📄 {filename}"):

            st.write(f"**Document ID:** {document_id}")
            st.write(f"**Total Pages:** {len(document_data['pages'])}")
            st.write(f"**Total Chunks:** {len(document_data['chunks'])}")
            st.write(f"**Stored Chunks:** {document_data['stored_count']}")

            with st.expander("View Extracted Text"):

                for page in document_data["pages"]:

                    st.markdown(
                        f"**Page {page['page_number']}**"
                    )

                    st.write(page["text"])

            with st.expander("View Generated Chunks"):

                for index, chunk in enumerate(
                    document_data["chunks"],
                    start=1
                ):

                    st.markdown(
                        f"**Chunk {index} — Page {chunk['page_number']}**"
                    )

                    st.write(chunk["text"])


# ==========================================
# 6. BM25 Debug Test
# ==========================================

if (
    st.session_state.chunks
    and st.session_state.bm25_index is not None
):

    with st.expander("BM25 Debug Test"):

        test_question = (
            "How does a PIC microcontroller program "
            "control input and output ports?"
        )

        test_results = search_bm25(
            bm25=st.session_state.bm25_index,
            chunks=st.session_state.chunks,
            question=test_question,
            limit=10,
            document_ids=st.session_state.document_ids
        )

        if test_results:

            for result in test_results:

                st.write(
                    f"{result['filename']} | "
                    f"Page {result['page_number']} | "
                    f"Score: {result['score']:.4f}"
                )

        else:

            st.warning("BM25 returned no results.")


# ==========================================
# 7. Ask Your Question
# ==========================================

if (
    st.session_state.processed_documents
    and st.session_state.bm25_index is not None
):

    st.divider()

    st.header("3. Ask Your Question")

    st.caption(
        "Your question will be searched across all processed PDF documents."
    )

    question = st.text_input(
        "Enter your question:",
        placeholder=(
            "How do hardware and software work together "
            "and what factors affect their design?"
        )
    )

    if st.button("Get Answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "Searching all documents and generating answer..."
                ):

                    sub_questions = decompose_question(question)

                    result = run_workflow(
                        question=question,
                        chunks=st.session_state.chunks,
                        bm25_index=st.session_state.bm25_index,
                        document_ids=st.session_state.document_ids
                    )

                st.divider()

                # Question Decomposition

                st.subheader("Question Decomposition")

                for index, sub_question in enumerate(
                    sub_questions,
                    start=1
                ):

                    st.write(f"{index}. {sub_question}")

                # Generated Answer

                st.subheader("Generated Answer")

                answer = result.get("answer", "")

                if answer:
                    st.write(answer)
                else:
                    st.warning(
                        "No relevant information was retrieved "
                        "from the uploaded documents."
                    )

                # Source Verification

                st.subheader("Source Verification")

                verification_results = result.get(
                    "verification_results",
                    []
                )

                verification_error = result.get(
                    "verification_error",
                    ""
                )

                if verification_error:

                    st.error(
                        f"Verification error: {verification_error}"
                    )

                elif verification_results:

                    supported = sum(
                        item.get("status") == "Supported"
                        for item in verification_results
                    )

                    partially_supported = sum(
                        item.get("status") == "Partially Supported"
                        for item in verification_results
                    )

                    not_supported = sum(
                        item.get("status") == "Not Supported"
                        for item in verification_results
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Supported", supported)
                    col2.metric("Partially Supported", partially_supported)
                    col3.metric("Not Supported", not_supported)

                    for index, item in enumerate(
                        verification_results,
                        start=1
                    ):

                        with st.expander(
                            f"Claim {index}: {item.get('status', 'Unknown')}"
                        ):

                            st.write(
                                "**Claim:**",
                                item.get("claim", "")
                            )

                            st.write(
                                "**Status:**",
                                item.get("status", "")
                            )

                            st.write(
                                "**Evidence:**",
                                item.get("evidence", "")
                            )

                            source_pages = item.get("source_pages", [])
                            source_files = item.get("source_files", [])

                            if source_pages:

                                for filename, page in zip(
                                    source_files,
                                    source_pages
                                ):

                                    st.markdown(
                                        f"**Source:** {filename} — Page {page}"
                                    )

                            else:

                                st.write("**Source:** No source found.")

                            st.write(
                                "**Evidence Match Score:**",
                                item.get("match_score", "N/A")
                            )

                else:

                    st.info(
                        "No verification results were returned."
                    )

                # Retrieved Sources

                st.subheader("Retrieved Sources")

                retrieved_results = result.get(
                    "reranked_results",
                    []
                )

                if retrieved_results:

                    for index, item in enumerate(
                        retrieved_results,
                        start=1
                    ):

                        filename = item.get(
                            "filename",
                            "Unknown document"
                        )

                        page_number = item.get(
                            "page_number",
                            "Unknown"
                        )

                        with st.expander(
                            f"Result {index} — {filename} — Page {page_number}"
                        ):

                            st.write("**Document:**", filename)
                            st.write("**Page:**", page_number)
                            st.write(item.get("text", ""))

                            st.write(
                                "Hybrid Score:",
                                item.get("score")
                            )

                            st.write(
                                "Reranker Score:",
                                item.get("rerank_score")
                            )

                else:

                    st.info("No sources were retrieved.")

            except Exception as error:

                st.error(
                    f"An error occurred while answering: {error}"
                )


# ==========================================
# 8. Instructions
# ==========================================

else:

    st.info(
        "Please upload and process one or more PDF documents "
        "before asking questions."
    )
