import os
import sys
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load environment variables from .env file (e.g., GOOGLE_API_KEY)
load_dotenv()

def main():
    # Determine the PDF file to load
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        # Check for Complete_Trees_DSA_Learning_Guide.pdf or any other .pdf file in the directory
        default_pdf = "Complete_Trees_DSA_Learning_Guide.pdf"
        if os.path.exists(default_pdf):
            pdf_path = default_pdf
        else:
            pdf_files = [f for f in os.listdir(".") if f.endswith(".pdf")]
            pdf_path = pdf_files[0] if pdf_files else "sample.pdf"

    if not os.path.exists(pdf_path):
        print(f"Error: PDF file '{pdf_path}' not found.")
        print("Please place your PDF file in this directory or pass its path as an argument:")
        print("    python ingest.py path/to/document.pdf")
        sys.exit(1)

    print(f"Loading PDF: {pdf_path}")

    # 2. Load PDF using LangChain's PyPDFLoader
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Successfully loaded {len(documents)} page(s) from {pdf_path}.")

    # 3. Split into chunks of 500 characters with 50 characters overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)

    # 4. Print statements showing how many chunks were created
    print(f"Total chunks created: {len(chunks)}")

    # Check for Google API key
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("\n[Warning] GOOGLE_API_KEY or GEMINI_API_KEY is not set.")
        print("Please set your API key in a .env file or as an environment variable:")
        print('    export GOOGLE_API_KEY="your_api_key_here"\n')

    # 5. Generate embeddings and store them in a local Chroma vector database folder called 'db'
    print("Generating embeddings using Google Generative AI (models/gemini-embedding-001)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    db_path = "./db"
    print(f"Storing chunks in local Chroma vector database at '{db_path}'...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )

    print(f"Successfully ingested and stored {len(chunks)} chunks in '{db_path}'.")

if __name__ == "__main__":
    main()
