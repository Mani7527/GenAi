import os;
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama


load_dotenv()
llm_model = os.getenv("LLM_MODEL", "llama3.2")
def ask(question: str):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        collection_name="company_data",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    llm = ChatOllama(
        model=llm_model,
        temperature=0
    )

    docs = retriever.invoke(question)

    if not docs:
        return "Information not found in the PDF."

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
You are a helpful company information assistant.
Answer the question using ONLY the provided context.
If the answer is not available in the context,
say "Information not found in the PDF."
Context:
{context}
Question:
{question}
"""
    