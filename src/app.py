
import streamlit as st
import tempfile
import os
import pandas as pd

from document_loader import load_document
from text_chunker import chunk_documents
from rag_engine import RAGEngine


# PAGE CONFIGURATION
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
[data-testid="stSidebar"] {
    background-color: #14213d;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #14213d;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)


# SESSION STATE
if "engine" not in st.session_state:
    st.session_state.engine = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "page_count" not in st.session_state:
    st.session_state.page_count = 0

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


# SIDEBAR
with st.sidebar:

    st.title("📚 DocuMind AI")
    st.caption("Document Intelligence Platform")

    page = st.radio(
        "Navigation",
        ["Dashboard", "AI Assistant", "About"]
    )

    st.divider()

    st.subheader("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose PDF or TXT",
        type=["pdf", "txt"]
    )

    if uploaded_file is not None:

        if st.button("Process Document", use_container_width=True):

            file_extension = os.path.splitext(
                uploaded_file.name
            )[1]

            temp_path = None

            try:
                with st.spinner("Processing document..."):

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=file_extension
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    pages = load_document(temp_path)

                    chunks = chunk_documents(
                        pages,
                        chunk_size=500,
                        overlap=100
                    )

                    if not chunks:
                        st.error("No readable text found.")

                    else:
                        engine = RAGEngine()
                        engine.add_documents(chunks)

                        st.session_state.engine = engine
                        st.session_state.document_name = uploaded_file.name
                        st.session_state.page_count = len(pages)
                        st.session_state.chunk_count = len(chunks)
                        st.session_state.messages = []

                        st.success("Document processed successfully!")

            except Exception as error:
                st.error(f"Processing failed: {error}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# MAIN HEADER
st.markdown(
    '<div class="main-title">DocuMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your intelligent document assistant</div>',
    unsafe_allow_html=True
)

st.write("")


# DASHBOARD
if page == "Dashboard":

    st.header("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Documents Loaded",
            1 if st.session_state.engine else 0
        )

    with col2:
        st.metric(
            "Pages Processed",
            st.session_state.page_count
        )

    with col3:
        st.metric(
            "Text Chunks",
            st.session_state.chunk_count
        )

    st.divider()

    st.subheader("Document Analytics")

    if st.session_state.engine:

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            st.write("### Document Statistics")

            stats = pd.DataFrame({
                "Category": ["Pages", "Text Chunks"],
                "Count": [
                    st.session_state.page_count,
                    st.session_state.chunk_count
                ]
            })

            st.bar_chart(stats.set_index("Category"))

        with chart_col2:

            st.write("### Processing Summary")

            summary = pd.DataFrame({
                "Metric": ["Pages", "Text Chunks"],
                "Value": [
                    st.session_state.page_count,
                    st.session_state.chunk_count
                ]
            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

        st.success("Analytics generated successfully!")

    else:
        st.info("Upload and process a document to view analytics.")

    st.divider()

    st.subheader("Current Document")

    if st.session_state.document_name:

        st.success(
            f"Active: {st.session_state.document_name}"
        )

        st.write(f"Pages: {st.session_state.page_count}")

    else:
        st.info("Upload a document using the sidebar.")

    st.subheader("Getting Started")

    st.write(
        "1. Upload a PDF or TXT document.\n\n"
        "2. Process your document.\n\n"
        "3. Open AI Assistant.\n\n"
        "4. Ask questions about your document."
    )


# AI ASSISTANT
elif page == "AI Assistant":

    st.header("💬 AI Document Assistant")

    if st.session_state.engine is None:

        st.warning("Upload and process a document first.")

    else:

        st.info(
            f"Active document: {st.session_state.document_name}"
        )

        # CLEAR CHAT BUTTON
        if st.button("🗑️ Clear Chat"):

            st.session_state.messages = []
            st.rerun()

        # CHAT HISTORY
        for message in st.session_state.messages:

            with st.chat_message("user"):
                st.write(message["question"])

            with st.chat_message("assistant"):

                st.write(message["answer"])

                with st.expander("View Sources"):

                    for source in message["sources"]:
                        st.write(f"Page {source['page']}")

        # QUESTION INPUT
        question = st.chat_input(
            "Ask something about your document..."
        )

        if question:

            with st.spinner("Searching your document..."):

                response = st.session_state.engine.ask(question)

                st.session_state.messages.append({
                    "question": question,
                    "answer": response["answer"],
                    "sources": response["sources"]
                })

            st.rerun()


# ABOUT PAGE
elif page == "About":

    st.header("About DocuMind AI")

    st.write("""
    DocuMind AI is a document intelligence assistant
    that uses retrieval-based question answering.

    CORE TECHNOLOGIES

    - Python
    - Streamlit
    - Sentence Transformers
    - FAISS Vector Database
    - Natural Language Processing
    - Retrieval-Augmented Generation concepts

    MAIN CAPABILITIES

    - PDF and TXT document processing
    - Text chunking
    - AI embeddings
    - Semantic search
    - Question answering
    - Source page references
    - Analytics dashboard
    - Clear Chat functionality
    """)

    st.success(
        "DocuMind AI - Your Intelligent Document Assistant"
    )
