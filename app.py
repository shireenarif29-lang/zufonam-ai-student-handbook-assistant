
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ZUFONAM AI Student Handbook Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# INSTITUTIONAL BRANDING
# --------------------------------------------------

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <h2 style="color:#174A70; margin-bottom:5px;">
            ZIAUDDIN UNIVERSITY
        </h2>
        <h4 style="color:#555; margin-top:0;">
            FACULTY OF NURSING AND MIDWIFERY
        </h4>
        <h1 style="color:#174A70;">
            📘 AI STUDENT HANDBOOK ASSISTANT
        </h1>
        <p style="font-size:17px; color:#666;">
            Your Intelligent Academic Guide to Undergraduate
            and Postgraduate Programmes
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📚 Handbook Library")

    st.write(
        "Upload the approved university handbooks "
        "to prepare them for AI-powered searching."
    )

    st.subheader("1. Undergraduate Handbook")

    undergraduate_pdf = st.file_uploader(
        "Upload Undergraduate Student Handbook",
        type=["pdf"],
        key="undergraduate_pdf"
    )

    if undergraduate_pdf:
        st.success(
            f"Selected: {undergraduate_pdf.name}"
        )

    st.divider()

    st.subheader("2. Postgraduate Handbook")

    postgraduate_pdf = st.file_uploader(
        "Upload Postgraduate Student Handbook",
        type=["pdf"],
        key="postgraduate_pdf"
    )

    if postgraduate_pdf:
        st.success(
            f"Selected: {postgraduate_pdf.name}"
        )

    st.divider()

    st.subheader("Application Information")

    st.caption("Institution: Ziauddin University")
    st.caption("Faculty: Nursing and Midwifery")
    st.caption("AI Provider: Groq")
    st.caption("Search Technology: FAISS")

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------
# INITIALIZE CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# WELCOME SECTION
# --------------------------------------------------

st.subheader("Welcome to Your Academic Guide")

st.write(
    """
    Ask questions about academic policies, examination
    regulations, attendance, academic progression,
    research requirements and other matters documented
    in the ZUFONAM student handbooks.
    """
)

st.info(
    "This assistant will provide answers based on the "
    "uploaded university handbooks. Official university "
    "clarification should be sought when required."
)

# --------------------------------------------------
# HANDBOOK SEARCH MODE
# --------------------------------------------------

st.subheader("Select Your Handbook")

search_mode = st.radio(
    "Which handbook should the assistant consult?",
    [
        "Undergraduate Handbook",
        "Postgraduate Handbook",
        "Both Handbooks"
    ],
    horizontal=True
)

# --------------------------------------------------
# DOCUMENT STATUS
# --------------------------------------------------

st.subheader("Handbook Upload Status")

col1, col2 = st.columns(2)

with col1:
    if undergraduate_pdf:
        st.success("Undergraduate PDF selected")
    else:
        st.warning("Undergraduate PDF not uploaded")

with col2:
    if postgraduate_pdf:
        st.success("Postgraduate PDF selected")
    else:
        st.warning("Postgraduate PDF not uploaded")

# --------------------------------------------------
# CHAT HISTORY DISPLAY
# --------------------------------------------------

st.divider()
st.subheader("Ask Your Academic Question")

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

question = st.chat_input(
    "Type your academic question here..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        st.info(
            "Your question has been received. "
            "The PDF processing, intelligent handbook "
            "search and Groq AI response functions will "
            "be connected in the next development stages."
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": (
                "Your question has been received. "
                "The AI handbook search functionality "
                "is being developed."
            )
        }
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#777; padding:10px;">
        <p><b>Ziauddin University Faculty of Nursing and Midwifery</b></p>
        <p>AI Student Handbook Assistant | Academic Guidance</p>
        <p style="font-size:12px;">
            For informational purposes. Refer to official
            university authorities for formal clarification.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
