
from sentence_transformers import SentenceTransformer
import numpy as np
import streamlit as st


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource
def load_embedding_model():
    """
    Load and cache the sentence-transformer model.
    """

    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(texts):
    """
    Generate normalized embeddings for a list of text chunks.

    Normalization supports cosine similarity through
    FAISS inner-product search.
    """

    if not texts:
        return np.empty((0, 384), dtype="float32")

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embeddings, dtype="float32")


def generate_single_embedding(text):
    """
    Generate an embedding for a single user question.
    """

    model = load_embedding_model()

    embedding = model.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embedding, dtype="float32")
