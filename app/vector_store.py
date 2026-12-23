
from pathlib import Path
from threading import RLock
from uuid import uuid5, NAMESPACE_DNS

import streamlit as st
from qdrant_client import QdrantClient, models


# ==========================================
# 1. Database Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "qdrant_db"

COLLECTION_NAME = "research_documents"

VECTOR_SIZE = 384

qdrant_lock = RLock()


# ==========================================
# 2. Create Qdrant Client
# ==========================================

@st.cache_resource
def get_qdrant_client():

    DB_PATH.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(DB_PATH))


client = get_qdrant_client()


# ==========================================
# 3. Create Collection
# ==========================================

def create_collection(vector_size=VECTOR_SIZE):

    with qdrant_lock:

        if not client.collection_exists(COLLECTION_NAME):

            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE
                )
            )


# ==========================================
# 4. Delete Existing Document
# ==========================================

def delete_document(document_id):

    with qdrant_lock:

        if not client.collection_exists(COLLECTION_NAME):
            return

        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(
                                value=document_id
                            )
                        )
                    ]
                )
            )
        )


# ==========================================
# 5. Store Document Chunks
# ==========================================

def store_chunks(
    chunks,
    embeddings,
    document_id="default",
    filename="unknown.pdf"
):

    if not chunks:
        raise ValueError("No chunks were provided.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must match the number of embeddings."
        )

    if embeddings.shape[1] != VECTOR_SIZE:
        raise ValueError(
            f"Expected embedding size {VECTOR_SIZE}, "
            f"but received {embeddings.shape[1]}."
        )

    with qdrant_lock:

        create_collection(
            vector_size=embeddings.shape[1]
        )

        # Remove old chunks belonging to this document only
        delete_document(document_id)

        points = []

        for index, chunk in enumerate(chunks):

            chunk_id = f"{document_id}_{index}"

            # Generate a stable unique point ID
            point_id = str(
                uuid5(
                    NAMESPACE_DNS,
                    chunk_id
                )
            )

            points.append(
                models.PointStruct(
                    id=point_id,

                    vector=embeddings[index].tolist(),

                    payload={
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "filename": filename,
                        "text": chunk["text"],
                        "page_number": chunk["page_number"]
                    }
                )
            )

        client.upload_points(
            collection_name=COLLECTION_NAME,
            points=points,
            batch_size=10
        )

        return len(points)


# ==========================================
# 6. Search Relevant Chunks
# ==========================================

def search_chunks(
    query_vector,
    limit=3,
    document_id=None,
    document_ids=None
):

    with qdrant_lock:

        if not client.collection_exists(COLLECTION_NAME):
            return []

        search_filter = None

        # Search inside multiple selected documents
        if document_ids is not None:

            document_ids = list(document_ids)

            if not document_ids:
                return []

            search_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchAny(
                            any=document_ids
                        )
                    )
                ]
            )

        # Backward compatibility:
        # Search inside one specific document
        elif document_id is not None:

            search_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                            value=document_id
                        )
                    )
                ]
            )

        # If no document ID is provided,
        # search across all stored documents

        results = client.query_points(
            collection_name=COLLECTION_NAME,

            query=query_vector,

            query_filter=search_filter,

            limit=limit,

            with_payload=True
        )

        return results.points
