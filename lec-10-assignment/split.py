
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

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
    model="llama3.2",
    temperature=0
)

print("\n================================")
print("     COMPANY RAG CHATBOT")
print("================================")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ")

    if question.lower().strip() == "exit":
        print("Chatbot stopped.")
        break

    docs = retriever.invoke(question)

    if not docs:
        print("Bot: Information not found in the PDF.\n")
        continue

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

Answer:
"""

    response = llm.invoke(prompt)

    print("\nBot:", response.content)

    print("\nSources:")

    for doc in docs:
        page = doc.metadata.get("page", "Unknown")
        print(f"- PDF page: {page + 1 if isinstance(page, int) else page}")

    print("\n" + "-" * 40 + "\n")
             