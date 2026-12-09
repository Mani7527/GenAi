
import os
import tempfile
import hashlib
import chromadb
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

st.set_page_config(
    page_title="GenAI PDF RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 GenAI - PDF RAG Chatbot")
st.write("Upload a PDF and ask questions using Generative AI.")

DB_PATH = "./chroma_db"
COLLECTION_NAME = "company_documents"

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    return ChatOllama(
        model="llama3.2",
        temperature=0
    )

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file:

    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Process PDF"):

        with st.spinner("Loading PDF..."):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            try:
                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                st.write(f"PDF pages loaded: {len(documents)}")

                if not documents:
                    st.error("No pages found in the PDF.")
                    st.stop()

                with st.spinner("Creating semantic chunks..."):

                    embeddings = load_embeddings()

                    text_splitter = SemanticChunker(
                        embeddings,
                        breakpoint_threshold_type="percentile",
                        breakpoint_threshold_amount=95
                    )

                    chunks = text_splitter.split_documents(documents)

                    st.write(f"Semantic chunks created: {len(chunks)}")

                    if not chunks:
                        st.error("No text chunks were created.")
                        st.stop()

                with st.spinner("Generating embeddings..."):

                    os.makedirs(DB_PATH, exist_ok=True)

                    client = chromadb.PersistentClient(
                        path=DB_PATH
                    )

                    try:
                        client.delete_collection(
                            name=COLLECTION_NAME
                        )
                    except Exception:
                        pass

                    vectorstore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        collection_name=COLLECTION_NAME,
                        persist_directory=DB_PATH
                    )

                    st.session_state.vectorstore = vectorstore
                    st.session_state.processed = True

                st.success(
                    "PDF successfully processed and stored in ChromaDB!"
                )

                st.info(
                    f"Total pages: {len(documents)} | "
                    f"Total chunks: {len(chunks)}"
                )

            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

if st.session_state.get("processed", False):

    st.divider()
    st.subheader("💬 Chat with your PDF")

    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        with st.spinner("Searching and generating answer..."):

            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": 4}
            )

            retrieved_docs = retriever.invoke(question)

            if not retrieved_docs:

                st.warning(
                    "Information not found in the PDF."
                )

            else:

                context = "\n\n".join(
                    doc.page_content
                    for doc in retrieved_docs
                )

                prompt = f"""
You are a helpful document assistant.

Answer the question using ONLY the context below.

If the answer is not available in the context,
say: Information not found in the PDF.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

                llm = load_llm()
                response = llm.invoke(prompt)

                st.markdown("### 🤖 Answer")
                st.write(response.content)

                with st.expander("View retrieved source chunks"):

                    for index, doc in enumerate(
                        retrieved_docs, start=1
                    ):

                        page = doc.metadata.get(
                            "page", "Unknown"
                        )

                        st.markdown(
                            f"**Chunk {index} | Page "
                            f"{page + 1 if isinstance(page, int) else page}**"
                        )

                        st.write(doc.page_content)
                        st.divider()
