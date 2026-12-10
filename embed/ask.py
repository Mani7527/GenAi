import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI 
from load import load_pdf
from split import split_text
from retrieve import ask
from embed import build_vector_store

load_dotenv()

llm = ChatGoogleGenerativeAI(model = "models/gemini-pro-13b")

def ask(question,context):
    prompt = ("answer from the context.context:{context}.question:{question}")
    answer = llm.invoke(prompt)
    return answer.context

if __name__ == "__main__":
    text = load_pdf("sample.pdf/digital.pdf")
    texts = split_text(text)
    store = build_vector_store(texts)
    print("chat with your pdf: type 'exit.")
while True:
    question = input("question:")
    if question.lower() == "exit":
        break
    print(ask(question,retrieve(store, question)))
    

