
"""
ZUFONAM AI Student Handbook Assistant

Automatically loads centrally stored handbooks from the
GitHub repository and answers questions using RAG.
"""

from io import BytesIO
from pathlib import Path

import streamlit as st

from utils.pdf_processor import validate_pdf, extract_pdf_text
from utils.text_chunker import chunk_text
from utils.embeddings import generate_embeddings
from utils.vector_store import create_vector_store
from utils.rag_pipeline import generate_handbook_response


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ZUFONAM AI Student Handbook Assistant",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

UNDERGRADUATE_PDF = BASE_DIR / "UG HANDBOOK ZUFONAM 2025.pdf"
POSTGRADUATE_PDF = BASE_DIR / "Postgraduate Handbook 2025.pdf"


# --------------------------------------------------
# PDF PROCESSING
# --------------------------------------------------

class NamedBytesIO(BytesIO):
    """A PDF file held in memory with its original filename."""


def process_handbook(pdf_path, handbook_type):
    """Extract, chunk, embed, and index one handbook."""

    pdf_file = NamedBytesIO(pdf_path.read_bytes())
    pdf_file.name = pdf_path.name

    is_valid, message = validate_pdf(pdf_file)

    if not is_valid:
        raise ValueError(f"{pdf_path.name}: {message}")

    pages = extract_pdf_text(pdf_file, handbook_type)

    chunks = chunk_text(pages)

    if not chunks:
        raise ValueError(
            f"No readable text found in {pdf_path.name}."
        )

    embeddings = generate_embeddings(chunks)

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    return vector_store, len(chunks)


# --------------------------------------------------
# AUTOMATIC HANDBOOK LOADING
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_handbook_indexes(
    undergraduate_path,
    undergraduate_modified,
    undergraduate_size,
    postgraduate_path,
    postgraduate_modified,
    postgraduate_size
):
    """Build and cache both handbook search indexes."""

    undergraduate_store, undergraduate_count = process_handbook(
        Path(undergraduate_path),
        "Undergraduate"
    )

    postgraduate_store, postgraduate_count = process_handbook(
        Path(postgraduate_path),
        "Postgraduate"
    )

    return (
        undergraduate_store,
        undergraduate_count,
        postgraduate_store,
        postgraduate_count
    )


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🎓 ZUFONAM AI Student Handbook Assistant")

st.subheader(
    "Your AI-powered guide to Ziauddin University "
    "student handbook information"
)

st.write(
    "Ask questions about university policies, academic "
    "requirements, student responsibilities, and procedures. "
    "Answers are generated using the centrally stored "
    "undergraduate and postgraduate student handbooks."
)

st.divider()


# --------------------------------------------------
# CHECK HANDBOOK FILES
# --------------------------------------------------

st.header("📚 Handbook Availability")

missing_files = []

if not UNDERGRADUATE_PDF.is_file():
    missing_files.append(UNDERGRADUATE_PDF.name)

if not POSTGRADUATE_PDF.is_file():
    missing_files.append(POSTGRADUATE_PDF.name)

if missing_files:
    st.error(
        "The following handbook files could not be found "
        "in the GitHub repository:"
    )

    for filename in missing_files:
        st.write(f"- {filename}")

    st.info(
        "Please check the PDF filenames and confirm that "
        "both files are in the main repository directory."
    )

    st.stop()


# --------------------------------------------------
# AUTOMATIC INDEX GENERATION
# --------------------------------------------------

try:
    undergraduate_stat = UNDERGRADUATE_PDF.stat()
    postgraduate_stat = POSTGRADUATE_PDF.stat()

    with st.spinner(
        "Preparing the student handbooks for AI search. "
        "The first loading may take several minutes..."
    ):

        (
            undergraduate_store,
            undergraduate_count,
            postgraduate_store,
            postgraduate_count
        ) = load_handbook_indexes(
            str(UNDERGRADUATE_PDF),
            undergraduate_stat.st_mtime_ns,
            undergraduate_stat.st_size,
            str(POSTGRADUATE_PDF),
            postgraduate_stat.st_mtime_ns,
            postgraduate_stat.st_size
        )

    st.success("Both student handbooks are ready for questions.")

    status_col1, status_col2 = st.columns(2)

    with status_col1:
        st.metric(
            "Undergraduate handbook",
            "Ready",
            f"{undergraduate_count} searchable text chunks"
        )

    with status_col2:
        st.metric(
            "Postgraduate handbook",
            "Ready",
            f"{postgraduate_count} searchable text chunks"
        )

except Exception as e:
    st.error(
        f"Unable to prepare the student handbooks: {str(e)}"
    )
    st.stop()


st.divider()


# --------------------------------------------------
# STUDENT QUESTION SECTION
# --------------------------------------------------

st.header("💬 Ask the AI Student Assistant")

search_mode = st.selectbox(
    "Select the handbook you want to search",
    [
        "Undergraduate",
        "Postgraduate",
        "Both"
    ]
)

question = st.text_area(
    "Enter your question",
    placeholder=(
        "For example: What are the university's "
        "attendance requirements?"
    ),
    height=100
)

ask_button = st.button(
    "🔍 Ask Question",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# ANSWER GENERATION
# --------------------------------------------------

if ask_button:

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        try:
            with st.spinner(
                "Searching the handbooks and preparing your answer..."
            ):

                result = generate_handbook_response(
                    question=question.strip(),
                    undergraduate_store=undergraduate_store,
                    postgraduate_store=postgraduate_store,
                    search_mode=search_mode
                )

            st.subheader("Answer")
            st.write(result["answer"])

            if result["success"] and result["sources"]:

                st.subheader("📖 Sources")

                for source in result["sources"]:

                    pages = source.get("page_numbers", [])

                    if pages:
                        page_text = ", ".join(
                            str(page) for page in pages
                        )
                    else:
                        page_text = "Page not identified"

                    st.markdown(
                        f"""
**Handbook:** {source['handbook_type']}

**Document:** {source['document_name']}

**Page(s):** {page_text}
"""
                    )

                    st.divider()

                with st.expander(
                    "View supporting handbook excerpts"
                ):

                    for number, chunk in enumerate(
                        result["retrieved_chunks"],
                        start=1
                    ):

                        st.markdown(f"**Evidence {number}**")

                        st.write(chunk["chunk_text"])

                        st.caption(
                            "Similarity score: "
                            f"{chunk.get('score', 0):.3f}"
                        )

                        st.divider()

        except Exception as e:
            st.error(
                f"Unable to process your question: {str(e)}"
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ZUFONAM AI Student Handbook Assistant | "
    "Ziauddin University Faculty of Nursing and Midwifery"
)

st.caption(
    "This assistant provides information from the "
    "centrally stored student handbooks. For official "
    "clarification, please contact the relevant university office."
)
