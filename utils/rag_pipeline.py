
"""
This module manages the Retrieval-Augmented Generation (RAG) pipeline.

It retrieves relevant evidence from undergraduate and postgraduate
handbooks and prepares grounded answers with source citations.
"""

from utils.embeddings import generate_embeddings, generate_query_embedding
from utils.vector_store import search_vector_store
from utils.groq_client import generate_answer


DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.30


def build_context(retrieved_chunks):
    """
    Prepare retrieved handbook passages for the language model.
    """

    if not retrieved_chunks:
        return ""

    context_parts = []

    for number, chunk in enumerate(retrieved_chunks, start=1):

        handbook_type = chunk.get("handbook_type", "Unknown")
        document_name = chunk.get("document_name", "Unknown document")
        page_numbers = chunk.get("page_numbers", [])
        chunk_text = chunk.get("chunk_text", "")

        if not chunk_text:
            continue

        if page_numbers:
            page_reference = ", ".join(
                str(page) for page in page_numbers
            )
        else:
            page_reference = "Page not identified"

        context_parts.append(
            f"""
EVIDENCE {number}
Handbook: {handbook_type}
Document: {document_name}
Page: {page_reference}

Text:
{chunk_text}
"""
        )

    return "\n\n".join(context_parts)


def retrieve_handbook_evidence(
    question,
    undergraduate_store=None,
    postgraduate_store=None,
    search_mode="Both",
    top_k=DEFAULT_TOP_K,
    threshold=DEFAULT_SIMILARITY_THRESHOLD
):
    """
    Retrieve relevant evidence from the selected handbook indexes.

    Search modes:
        Undergraduate
        Postgraduate
        Both
    """

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    valid_modes = [
        "Undergraduate",
        "Postgraduate",
        "Both"
    ]

    if search_mode not in valid_modes:
        raise ValueError("Invalid handbook search mode.")

    query_embedding = generate_query_embedding(question.strip())

    retrieved_chunks = []

    if search_mode in ["Undergraduate", "Both"]:
        if undergraduate_store:
            undergraduate_results = search_vector_store(
                undergraduate_store,
                query_embedding,
                top_k=top_k,
                threshold=threshold
            )
            retrieved_chunks.extend(undergraduate_results)

    if search_mode in ["Postgraduate", "Both"]:
        if postgraduate_store:
            postgraduate_results = search_vector_store(
                postgraduate_store,
                query_embedding,
                top_k=top_k,
                threshold=threshold
            )
            retrieved_chunks.extend(postgraduate_results)

    # Rank combined results by similarity.
    retrieved_chunks.sort(
        key=lambda item: item.get("score", 0),
        reverse=True
    )

    return retrieved_chunks


def validate_evidence(retrieved_chunks):
    """
    Check whether relevant handbook evidence was retrieved.
    """

    if not retrieved_chunks:
        return False

    return any(
        chunk.get("chunk_text", "").strip()
        for chunk in retrieved_chunks
    )


def generate_handbook_response(
    question,
    undergraduate_store=None,
    postgraduate_store=None,
    search_mode="Both",
    top_k=DEFAULT_TOP_K,
    threshold=DEFAULT_SIMILARITY_THRESHOLD
):
    """
    Run the complete RAG workflow and generate a grounded answer.
    """

    try:
        retrieved_chunks = retrieve_handbook_evidence(
            question=question,
            undergraduate_store=undergraduate_store,
            postgraduate_store=postgraduate_store,
            search_mode=search_mode,
            top_k=top_k,
            threshold=threshold
        )

        if not validate_evidence(retrieved_chunks):
            return {
                "answer": (
                    "I could not find sufficient supporting information "
                    "in the uploaded student handbooks to answer this "
                    "question. Please check the handbook or contact "
                    "the relevant university office."
                ),
                "sources": [],
                "retrieved_chunks": [],
                "success": True
            }

        context = build_context(retrieved_chunks)

        answer = generate_answer(
            question=question,
            retrieved_context=context
        )

        if not answer:
            raise ValueError("The AI service returned an empty answer.")

        sources = []

        for chunk in retrieved_chunks:
            source = {
                "handbook_type": chunk.get("handbook_type", "Unknown"),
                "document_name": chunk.get(
                    "document_name",
                    "Unknown document"
                ),
                "page_numbers": chunk.get("page_numbers", []),
                "score": chunk.get("score", 0)
            }

            if source not in sources:
                sources.append(source)

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "success": True
        }

    except Exception as e:
        return {
            "answer": f"Unable to generate a response: {str(e)}",
            "sources": [],
            "retrieved_chunks": [],
            "success": False
        }
