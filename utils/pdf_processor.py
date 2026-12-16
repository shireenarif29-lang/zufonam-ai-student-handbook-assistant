
"""
This module provides functions to validate, extract text from,
and retrieve information about uploaded PDF files.
"""

from pypdf import PdfReader


def validate_pdf(uploaded_file):
    """
    Validate an uploaded PDF file.

    Returns:
        tuple: (is_valid, message)
    """

    if uploaded_file is None:
        return False, "No PDF file was uploaded."

    if not uploaded_file.name.lower().endswith(".pdf"):
        return False, "Please upload a valid PDF file."

    try:
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)

        if reader.is_encrypted:
            return False, "The PDF is password-protected."

        if len(reader.pages) == 0:
            return False, "The PDF contains no pages."

        uploaded_file.seek(0)
        return True, "PDF validated successfully."

    except Exception as e:
        return False, f"Unable to read PDF: {str(e)}"

    finally:
        uploaded_file.seek(0)


def extract_pdf_text(uploaded_file, handbook_type):
    """
    Extract text page by page from an uploaded PDF.

    Parameters:
        uploaded_file: Uploaded PDF file.
        handbook_type: Undergraduate or Postgraduate.

    Returns:
        list: Extracted text with page and handbook metadata.
    """

    pages_data = []

    try:
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)

        if reader.is_encrypted:
            raise ValueError("The PDF is password-protected.")

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""
            text = text.strip()

            if not text:
                continue

            pages_data.append({
                "text": text,
                "page": page_number,
                "handbook": handbook_type,
                "source": uploaded_file.name
            })

        if not pages_data:
            raise ValueError(
                "No readable text was found in this PDF. "
                "It may be a scanned document requiring OCR."
            )

        return pages_data

    except Exception as e:
        raise ValueError(
            f"PDF extraction failed: {str(e)}"
        ) from e

    finally:
        uploaded_file.seek(0)


def get_pdf_info(uploaded_file):
    """
    Retrieve basic information about an uploaded PDF.

    Returns:
        dict: PDF filename, page count, and file size.
    """

    try:
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)

        if reader.is_encrypted:
            raise ValueError("The PDF is password-protected.")

        return {
            "filename": uploaded_file.name,
            "total_pages": len(reader.pages),
            "file_size": len(uploaded_file.getvalue())
        }

    except Exception as e:
        raise ValueError(
            f"Unable to retrieve PDF information: {str(e)}"
        ) from e

    finally:
        uploaded_file.seek(0)
