import os
import sys
import warnings

# Suppress library deprecation and info warnings for clean terminal output
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import warnings
warnings.filterwarnings("ignore")

# 1. Load environment variables (API Key)
load_dotenv()

def main():
    db_path = "./db"
    if not os.path.exists(db_path):
        print(f"Error: Vector database folder '{db_path}' not found.")
        print("Please run 'python ingest.py' first to populate the database.")
        sys.exit(1)

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY or GEMINI_API_KEY environment variable is missing.")
        print("Please add it to your .env file or export it in your shell.")
        sys.exit(1)

    print("Loading vector database from './db'...")

    # 2. Load the Chroma database and embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma(persist_directory=db_path, embedding_function=embeddings)

    # 3. Create retriever to fetch top 3 most relevant chunks
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # 4. Define prompt template and initialize chat model
    template = """You are a helpful assistant answering questions based on the provided document.
Use the following pieces of retrieved context to answer the question.
If the answer is not contained in the context, state that the document does not contain that information.

Context:
{context}

Question: {question}

Answer:"""
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 5. Build the LangChain LCEL chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n" + "=" * 50)
    print("RAG Q&A System Ready! Type your question below.")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 50)

    # 6. Terminal interactive loop
    while True:
        try:
            question = input("\nAsk a question: ").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break

            print("\nSearching and generating answer...")
            answer = rag_chain.invoke(question)
            print("\n--- Answer ---")
            print(str(answer).strip())
            print("-" * 14)
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

if __name__ == "__main__":
    main()
