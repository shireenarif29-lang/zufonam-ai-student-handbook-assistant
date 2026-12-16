
"""
ZUFONAM AI Student Handbook Assistant

A Retrieval-Augmented Generation (RAG) application that answers
student questions using uploaded undergraduate and postgraduate
student handbooks.
"""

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


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "undergraduate_store" not in st.session_state:
    st.session_state.undergraduate_store = None

if "postgraduate_store" not in st.session_state:
    st.session_state.postgraduate_store = None

if "undergraduate_ready" not in st.session_state:
    st.session_state.undergraduate_ready = False

if "postgraduate_ready" not in st.session_state:
    st.session_state.postgraduate_ready = False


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
    "Answers are generated using the uploaded student handbooks."
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📚 Handbook Management")

st.sidebar.info(
    "Upload the relevant undergraduate and postgraduate "
    "student handbooks to activate the assistant."
)

st.sidebar.caption(
    "PDF files are processed for searching. Uploaded documents "
    "and their indexes are currently held in the active session."
)


# --------------------------------------------------
# PDF UPLOAD SECTION
# --------------------------------------------------

st.header("1. Upload Student Handbooks")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Undergraduate Handbooks")

    undergraduate_files = st.file_uploader(
        "Upload undergraduate handbook PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="undergraduate_upload"
    )

with col2:
    st.subheader("Postgraduate Handbooks")

    postgraduate_files = st.file_uploader(
        "Upload postgraduate handbook PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="postgraduate_upload"
    )


# --------------------------------------------------
# HANDBOOK PROCESSING FUNCTION
# --------------------------------------------------

def process_handbooks(uploaded_files, handbook_type):

    if not uploaded_files:
        return None, 0

    all_pages = []

    progress = st.progress(0)
    status = st.empty()

    total_files = len(uploaded_files)

    for file_number, uploaded_file in enumerate(
        uploaded_files,
        start=1
    ):

        status.write(
            f"Processing {uploaded_file.name}..."
        )

        is_valid, message = validate_pdf(uploaded_file)

        if not is_valid:
            raise ValueError(
                f"{uploaded_file.name}: {message}"
            )

        extracted_pages = extract_pdf_text(
            uploaded_file,
            handbook_type
        )

        all_pages.extend(extracted_pages)

        progress.progress(
            int((file_number / total_files) * 50)
        )

    status.write("Splitting handbook text into chunks...")

    chunks = chunk_text(all_pages)

    if not chunks:
        raise ValueError(
            f"No readable text chunks found in {handbook_type} handbooks."
        )

    progress.progress(60)

    status.write("Generating semantic embeddings...")

    embeddings = generate_embeddings(chunks)

    progress.progress(90)

    status.write("Building FAISS search index...")

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    progress.progress(100)
    status.success(
        f"{handbook_type} handbooks processed successfully!"
    )

    return vector_store, len(chunks)


# --------------------------------------------------
# BUILD HANDBOOK INDEXES
# --------------------------------------------------

st.header("2. Prepare Handbook Search Indexes")

if st.button(
    "⚙️ Process Uploaded Handbooks",
    type="primary",
    use_container_width=True
):

    if not undergraduate_files and not postgraduate_files:
        st.warning(
            "Please upload at least one undergraduate or "
            "postgraduate handbook PDF."
        )

    else:

        try:

            if undergraduate_files:

                with st.spinner(
                    "Preparing undergraduate handbooks..."
                ):

                    store, count = process_handbooks(
                        undergraduate_files,
                        "Undergraduate"
                    )

                    st.session_state.undergraduate_store = store
                    st.session_state.undergraduate_ready = True

                    st.success(
                        f"Undergraduate index ready: {count} text chunks."
                    )

            if postgraduate_files:

                with st.spinner(
                    "Preparing postgraduate handbooks..."
                ):

                    store, count = process_handbooks(
                        postgraduate_files,
                        "Postgraduate"
                    )

                    st.session_state.postgraduate_store = store
                    st.session_state.postgraduate_ready = True

                    st.success(
                        f"Postgraduate index ready: {count} text chunks."
                    )

        except Exception as e:

            st.error(
                f"Handbook processing failed: {str(e)}"
            )


# --------------------------------------------------
# HANDBOOK STATUS
# --------------------------------------------------

st.divider()

st.header("3. Handbook Availability")

status_col1, status_col2 = st.columns(2)

with status_col1:

    if st.session_state.undergraduate_ready:
        st.success("Undergraduate handbook: Ready")
    else:
        st.warning("Undergraduate handbook: Not processed")


with status_col2:

    if st.session_state.postgraduate_ready:
        st.success("Postgraduate handbook: Ready")
    else:
        st.warning("Postgraduate handbook: Not processed")


# --------------------------------------------------
# STUDENT QUESTION SECTION
# --------------------------------------------------

st.divider()

st.header("4. Ask the AI Student Assistant")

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
# QUESTION VALIDATION AND ANSWER GENERATION
# --------------------------------------------------

if ask_button:

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        undergraduate_store = (
            st.session_state.undergraduate_store
        )

        postgraduate_store = (
            st.session_state.postgraduate_store
        )

        if search_mode == "Undergraduate":

            if undergraduate_store is None:
                st.warning(
                    "Please upload and process an undergraduate "
                    "handbook first."
                )
                st.stop()

        elif search_mode == "Postgraduate":

            if postgraduate_store is None:
                st.warning(
                    "Please upload and process a postgraduate "
                    "handbook first."
                )
                st.stop()

        elif search_mode == "Both":

            if (
                undergraduate_store is None
                and postgraduate_store is None
            ):
                st.warning(
                    "Please upload and process at least one handbook."
                )
                st.stop()

        try:

            with st.spinner(
                "Searching handbooks and preparing your answer..."
            ):

                result = generate_handbook_response(
                    question=question,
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

                        st.markdown(
                            f"**Evidence {number}**"
                        )

                        st.write(chunk["chunk_text"])

                        st.caption(
                            f"Similarity score: "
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
    "This assistant provides information from uploaded "
    "student handbooks. For official clarification, "
    "please contact the relevant university office."
)
