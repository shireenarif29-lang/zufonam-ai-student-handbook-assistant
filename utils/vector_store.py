
import faiss
import numpy as np


def create_vector_index(embeddings):
    """
    Create a FAISS index using normalized embeddings.

    Inner product on normalized vectors is equivalent
    to cosine similarity.
    """

    if embeddings is None or len(embeddings) == 0:
        raise ValueError("No embeddings provided for indexing.")

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array.")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def search_vector_index(
    index,
    metadata,
    query_embedding,
    top_k=4,
    similarity_threshold=0.30
):
    """
    Search a FAISS index and return relevant handbook chunks.

    The metadata list must correspond to the vectors
    in the FAISS index.
    """

    if index is None or index.ntotal == 0:
        return []

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    if query_embedding.shape[1] != index.d:
        raise ValueError("Query embedding dimension does not match index.")

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, position in zip(scores[0], indices[0]):

        if position < 0:
            continue

        if position >= len(metadata):
            continue

        if float(score) < similarity_threshold:
            continue

        result = metadata[position].copy()

        result["similarity_score"] = float(score)

        results.append(result)

    return results


def build_handbook_store(chunks, embeddings, handbook_type):
    """
    Build an independent vector store for one handbook.
    """

    if not chunks:
        raise ValueError("No chunks available for this handbook.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    filtered_chunks = [
        chunk for chunk in chunks
        if chunk.get("handbook_type") == handbook_type
    ]

    if len(filtered_chunks) != len(chunks):
        raise ValueError(
            "Chunks contain mixed or incorrect handbook types."
        )

    index = create_vector_index(embeddings)

    return {
        "index": index,
        "metadata": filtered_chunks,
        "handbook_type": handbook_type
    }
