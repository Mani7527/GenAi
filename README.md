# 🤖 GenAI Course & Projects Repository

A collection of Generative AI lecture notes, practical exercises, and hands-on projects exploring Large Language Models (LLMs), Prompt Engineering, Vector Databases, and Retrieval-Augmented Generation (RAG).

---

## 📂 Repository Contents

| Directory | Topic / Project | Key Technologies | Description |
| :--- | :--- | :--- | :--- |
| **[`lec-01`](lec-01/)** | AI Tutor & LLM API Integration | Python, Google Gemini (`gemini-2.5-flash`), `dotenv` | Fast CLI-based interactive AI tutor with structured JSON output and error/rate-limit handling. |
| **[`lec-02`](lec-02/)** | Document Ingestion & RAG System | LangChain, ChromaDB, Google Gemini Embeddings & Chat | Complete RAG pipeline that loads and chunks PDF documents, builds a vector database, and performs grounded Q&A. |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Google Gemini API Key ([Google AI Studio](https://aistudio.google.com/))

### General Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/Mani7527/GenAi.git
   cd GenAi
   ```
2. Navigate to any lecture folder (`lec-01` or `lec-02`) and follow the respective `README.md` instructions to set up your `.env` file and install dependencies.

---

## 🔒 Security Note
Never commit `.env` files or hardcode API keys into source code. Always copy `.env.example` to `.env` and store your secrets locally.
