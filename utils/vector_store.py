
"""
This module creates and manages separate FAISS vector indexes
for undergraduate and postgraduate student handbooks.

It supports similarity-based retrieval while preserving
handbook metadata for accurate source citations.
"""

import faiss
import numpy as np


DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.30
EMBEDDING_DIMENSION = 384


def create_vector_store(chunks, embeddings):
    """
    Create a FAISS index for a collection of handbook chunks.

    Args:
        chunks: List of chunk dictionaries.
        embeddings: Normalized NumPy embedding array.

    Returns:
        A dictionary containing the FAISS index and chunk metadata.
    """

    if not chunks:
        raise ValueError("No text chunks were provided.")

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must match the number of embeddings."
        )

    if embeddings.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIMENSION}, "
            f"but received {embeddings.shape[1]}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    # Normalize embeddings for cosine similarity.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("One or more embeddings have zero magnitude.")

    embeddings = embeddings / norms

    # Create a FAISS index using inner product.
    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    index.add(embeddings)

    return {
        "index": index,
        "chunks": chunks,
        "total_chunks": len(chunks),
        "embedding_dimension": EMBEDDING_DIMENSION
    }


def search_vector_store(
    vector_store,
    query_embedding,
    top_k=DEFAULT_TOP_K,
    threshold=DEFAULT_SIMILARITY_THRESHOLD
):
    """
    Search a FAISS index and return the most relevant chunks.

    Args:
        vector_store: Dictionary returned by create_vector_store().
        query_embedding: Embedding of the user's question.
        top_k: Maximum number of results.
        threshold: Minimum cosine similarity score.

    Returns:
        A list of relevant chunk dictionaries with similarity scores.
    """

    if not vector_store:
        return []

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not 0 <= threshold <= 1:
        raise ValueError("Similarity threshold must be between 0 and 1.")

    index = vector_store.get("index")
    chunks = vector_store.get("chunks", [])

    if index is None or index.ntotal == 0 or not chunks:
        return []

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
        raise ValueError("Query embedding must contain exactly one vector.")

    if query_embedding.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError("Query embedding has an incorrect dimension.")

    if not np.isfinite(query_embedding).all():
        raise ValueError("Query embedding contains invalid values.")

    norm = np.linalg.norm(query_embedding)

    if norm == 0:
        raise ValueError("Query embedding has zero magnitude.")

    query_embedding = query_embedding / norm

    search_count = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        search_count
    )

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):

        if chunk_index < 0:
            continue

        similarity_score = float(score)

        if similarity_score < threshold:
            continue

        result = chunks[int(chunk_index)].copy()
        result["score"] = similarity_score

        results.append(result)

    return results


def get_vector_store_info(vector_store):
    """
    Return basic information about a vector store.
    """

    if not vector_store:
        return {
            "total_chunks": 0,
            "embedding_dimension": EMBEDDING_DIMENSION
        }

    return {
        "total_chunks": vector_store.get("total_chunks", 0),
        "embedding_dimension": vector_store.get(
            "embedding_dimension",
            EMBEDDING_DIMENSION
        )
    }
