
"""
This module provides functions to split extracted handbook text
into smaller overlapping chunks while preserving document identity,
page numbers, and source metadata for accurate retrieval and citations.
"""

import hashlib


DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


def generate_chunk_id(handbook_type, document_name, chunk_text):
    """
    Generate a stable unique identifier for each text chunk.
    """

    unique_content = (
        f"{handbook_type}|{document_name}|{chunk_text}"
    )

    return hashlib.sha256(
        unique_content.encode("utf-8")
    ).hexdigest()[:16]


def chunk_text(
    pages_data,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP
):
    """
    Split extracted handbook pages into overlapping text chunks.

    Parameters:
        pages_data: List of extracted page records from pdf_processor.
        chunk_size: Maximum chunk size in characters (default 800).
        chunk_overlap: Number of overlapping characters (default 100).

    Returns:
        list: Text chunks with document and page metadata.
    """

    if not pages_data:
        return []

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    # Group pages by handbook and document to prevent mixing sources.
    documents = {}

    for page_record in pages_data:

        page_text = page_record.get(
            "text", page_record.get("page_text", "")
        )

        if not page_text or not page_text.strip():
            continue

        handbook_type = page_record.get(
            "handbook_type",
            page_record.get("handbook", "Unknown")
        )

        document_name = page_record.get(
            "document_name",
            page_record.get("source", "Unknown")
        )

        page_number = page_record.get(
            "page_number",
            page_record.get("page")
        )

        if page_number is None:
            raise ValueError(
                "Page number is missing from extracted page metadata."
            )

        document_key = (handbook_type, document_name)

        if document_key not in documents:
            documents[document_key] = []

        documents[document_key].append({
            "text": page_text.strip(),
            "page_number": int(page_number)
        })

    all_chunks = []

    # Process each document independently.
    for (handbook_type, document_name), pages in documents.items():

        combined_text = ""
        page_ranges = []

        # Combine pages while retaining their original page locations.
        for page in pages:

            if combined_text:
                combined_text += "\n\n"

            start_position = len(combined_text)
            combined_text += page["text"]
            end_position = len(combined_text)

            page_ranges.append({
                "start": start_position,
                "end": end_position,
                "page_number": page["page_number"]
            })

        # Generate overlapping chunks.
        start = 0

        while start < len(combined_text):

            end = min(start + chunk_size, len(combined_text))

            current_chunk = combined_text[start:end].strip()

            if current_chunk:

                # Identify every original page represented in this chunk.
                source_pages = []

                for page_range in page_ranges:

                    overlaps_page = (
                        start < page_range["end"]
                        and end > page_range["start"]
                    )

                    if overlaps_page:
                        source_pages.append(
                            page_range["page_number"]
                        )

                source_pages = sorted(set(source_pages))

                chunk_record = {
                    "chunk_id": generate_chunk_id(
                        handbook_type,
                        document_name,
                        current_chunk
                    ),
                    "handbook_type": handbook_type,
                    "document_name": document_name,
                    "page_numbers": source_pages,
                    "chunk_text": current_chunk
                }

                all_chunks.append(chunk_record)

            if end >= len(combined_text):
                break

            start += chunk_size - chunk_overlap

    return all_chunks


def get_chunk_count(chunks):
    """
    Return the total number of generated text chunks.
    """

    return len(chunks)
