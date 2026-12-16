
def create_chunks(
    extracted_pages,
    chunk_size=800,
    overlap=100
):
    """
    Divide extracted PDF pages into overlapping text chunks.

    Each chunk retains handbook identity, document name,
    original page numbers, and a unique chunk ID.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []

    for page_record in extracted_pages:

        text = page_record["page_text"]
        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunk_id = f"{page_record['handbook_type']}_{page_record['page_number']}_{len(chunks) + 1}"

                chunks.append({
                    "chunk_id": chunk_id,
                    "handbook_type": page_record["handbook_type"],
                    "document_name": page_record["document_name"],
                    "page_numbers": [page_record["page_number"]],
                    "text": chunk_text
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks
