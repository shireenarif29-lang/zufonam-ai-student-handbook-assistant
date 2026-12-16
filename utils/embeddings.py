
"""
This module provides functions to load the Sentence Transformer
embedding model, generate text embeddings, and normalize vectors
for semantic similarity search using FAISS.
"""

import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer


# Embedding model configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Default batch size for embedding generation
DEFAULT_BATCH_SIZE = 32


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    """
    Load and cache the Sentence Transformer model.

    Returns:
        SentenceTransformer: Loaded embedding model.
    """

    try:
        model = SentenceTransformer(MODEL_NAME)
        return model

    except Exception as e:
        raise RuntimeError(
            f"Unable to load embedding model: {str(e)}"
        ) from e


def generate_embeddings(texts, batch_size=DEFAULT_BATCH_SIZE):
    """
    Generate normalized embeddings for a collection of texts.

    Parameters:
        texts: List of text strings or handbook chunk records.
        batch_size: Number of texts processed at a time.

    Returns:
        numpy.ndarray: Normalized embeddings as float32 vectors.
    """

    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    # Accept either plain text or chunk dictionaries.
    processed_texts = []

    for item in texts:

        if isinstance(item, dict):
            text = item.get("chunk_text", "")
        else:
            text = item

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "All embedding inputs must contain non-empty text."
            )

        processed_texts.append(text.strip())

    try:
        model = load_embedding_model()

        embeddings = model.encode(
            processed_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return np.asarray(embeddings, dtype=np.float32)

    except Exception as e:
        raise RuntimeError(
            f"Embedding generation failed: {str(e)}"
        ) from e


def generate_query_embedding(query):
    """
    Generate a normalized embedding for a student question.

    Parameters:
        query: Student's natural-language question.

    Returns:
        numpy.ndarray: Normalized query embedding.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    try:
        embeddings = generate_embeddings([query])

        return embeddings

    except Exception as e:
        raise RuntimeError(
            f"Query embedding generation failed: {str(e)}"
        ) from e


def get_embedding_dimension():
    """
    Return the dimensionality of the embedding model.

    Returns:
        int: Embedding vector dimension.
    """

    model = load_embedding_model()

    return model.get_sentence_embedding_dimension()
