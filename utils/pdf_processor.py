
from pypdf import PdfReader
from io import BytesIO


def extract_pdf_text(uploaded_file, handbook_type):
    """
    Extract text from a PDF handbook page by page.

    Args:
        uploaded_file: Uploaded PDF file.
        handbook_type: Undergraduate or Postgraduate.

    Returns:
        extracted_pages: List of extracted page records.
        report: PDF processing summary.
    """

    extracted_pages = []
    empty_pages = []

    try:
        pdf_bytes = uploaded_file.getvalue()

        reader = PdfReader(BytesIO(pdf_bytes))

        total_pages = len(reader.pages)

        for page_number, page in enumerate(reader.pages, start=1):

            try:
                page_text = page.extract_text()

                if page_text and page_text.strip():

                    extracted_pages.append({
                        "handbook_type": handbook_type,
                        "document_name": uploaded_file.name,
                        "page_number": page_number,
                        "page_text": page_text.strip()
                    })

                else:
                    empty_pages.append(page_number)

            except Exception:
                empty_pages.append(page_number)

        report = {
            "document_name": uploaded_file.name,
            "handbook_type": handbook_type,
            "total_pages": total_pages,
            "extracted_pages": len(extracted_pages),
            "empty_or_unreadable_pages": empty_pages
        }

        return extracted_pages, report

    except Exception as error:

        raise ValueError(
            f"Unable to process PDF: {str(error)}"
        )
