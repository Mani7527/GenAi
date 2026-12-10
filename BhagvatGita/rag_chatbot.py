from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai


PDF_FILE = "The Bhagavad Gita.pdf"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
MODEL_NAME = "gemini-2.5-flash"


def read_pdf(file_path):
    reader = PdfReader(file_path)
    all_text = ""
    for page in reader.pages:
        page_text = page.extract_text() or ""
        all_text = all_text + page_text + "\n"
    return all_text


def split_into_chunks(text, chunk_size, overlap):
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = start + chunk_size - overlap
    return chunks


def build_search_index(chunks):
    vectorizer = TfidfVectorizer(stop_words="english")
    chunk_vectors = vectorizer.fit_transform(chunks)
    return vectorizer, chunk_vectors


def find_best_chunks(question, vectorizer, chunk_vectors, chunks, top_k):
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, chunk_vectors)[0]
    best_positions = scores.argsort()[::-1][:top_k]
    best_chunks = [chunks[i] for i in best_positions]
    return best_chunks


def ask_gemini(client, question, context_chunks):
    context = "\n---\n".join(context_chunks)
    prompt = f"""You are a helpful teacher who explains the Bhagavad Gita.
Answer the question using ONLY the passages below.
If the passages do not contain the answer, say "I could not find that in the book."
Keep the answer simple and short.

Passages from the book:
{context}

Question: {question}
Answer:"""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text


def main():
    print("Reading the PDF... (this takes a few seconds)")
    book_text = read_pdf(PDF_FILE)

    chunks = split_into_chunks(book_text, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Split the book into {len(chunks)} chunks.")

    vectorizer, chunk_vectors = build_search_index(chunks)

    client = genai.Client()

    print("Ready! Ask anything about the Bhagavad Gita. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question == "":
            continue

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        best_chunks = find_best_chunks(question, vectorizer, chunk_vectors, chunks, TOP_K)
        answer = ask_gemini(client, question, best_chunks)
        print("Bot:", answer, "\n")


if __name__ == "__main__":
    main()
