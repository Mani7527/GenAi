"""
app.py
------
Streamlit web UI for the GSoC & LFX 2027 Guide chatbot.

Usage:
    streamlit run app.py

Requires vector_store.json (run ingest.py first).
"""

import os
import json
import math
import streamlit as st
from google import genai
from dotenv import load_dotenv

load_dotenv()

STORE_PATH  = "vector_store.json"
EMBED_MODEL = "text-embedding-004"
CHAT_MODEL  = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOP_K       = 5

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GSoC & LFX 2027 Guide Bot",
    page_icon="🚀",
    layout="centered"
)


# ─── Load vector store (once, cached) ────────────────────────────────────────

@st.cache_resource(show_spinner="Loading knowledge base from PDF…")
def load_store():
    if not os.path.exists(STORE_PATH):
        return None
    with open(STORE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def cosine_similarity(a, b):
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


def retrieve(query, store, k=TOP_K):
    resp  = client.models.embed_content(model=EMBED_MODEL, contents=query)
    q_emb = resp.embeddings[0].values
    scored = sorted(store, key=lambda c: cosine_similarity(q_emb, c["embedding"]), reverse=True)
    return scored[:k]


SYSTEM_PROMPT = """You are a friendly, expert assistant for Indian CS students preparing 
for Google Summer of Code (GSoC) or LFX Mentorship 2027.

Answer ONLY based on the retrieved context below.
If the answer is not in the guide, say so clearly.

Be concise, practical and encouraging. Use bullet points where helpful."""


def ask_gemini(question, store, history):
    top_chunks = retrieve(question, store)
    context    = "\n\n---\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in top_chunks
    )
    history_text = ""
    for turn in history[-6:]:
        history_text += f"User: {turn['role'] == 'user' and turn['content']}\nAssistant: {turn['role'] == 'assistant' and turn['content']}\n\n"

    # Build clean history string
    history_lines = []
    for i in range(0, len(history) - 1, 2):
        if i + 1 < len(history):
            history_lines.append(f"User: {history[i]['content']}\nAssistant: {history[i+1]['content']}")
    history_text = "\n\n".join(history_lines[-3:])  # last 3 turns

    prompt = f"""{SYSTEM_PROMPT}

CONVERSATION HISTORY:
{history_text}

RETRIEVED CONTEXT FROM GUIDE:
{context}

USER QUESTION:
{question}

ANSWER:"""

    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text.strip(), top_chunks


# ─── UI Layout ───────────────────────────────────────────────────────────────

st.title("🚀 GSoC & LFX 2027 Guide Bot")
st.caption("Ask anything about the Open Source to GSoC & LFX 2027 guide by Vikas Patel.")

store = load_store()

if store is None:
    st.error(
        "⚠️ **Vector store not found!**\n\n"
        "Please run this command first:\n```\npython ingest.py\n```\n"
        "Then restart the app."
    )
    st.stop()

st.success(f"✅ Knowledge base loaded — {len(store)} chunks from the guide.", icon="📄")
st.divider()

# Sidebar with quick questions
with st.sidebar:
    st.header("💡 Quick Questions")
    quick_questions = [
        "What is the GSoC stipend for India?",
        "What is the LFX eligibility rule?",
        "Which orgs are best for beginners?",
        "What should I do in December 2026?",
        "How do I write a winning proposal?",
        "What is Hit Rate at K in RAG evaluation?",
        "How is MRR calculated?",
        "What are Level 1 beginner organisations?",
        "Can I apply to both GSoC and LFX?",
        "How should I talk to maintainers?",
    ]
    for q in quick_questions:
        if st.button(q, use_container_width=True):
            st.session_state["quick_input"] = q

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.markdown("**Model:** `gemini-2.5-flash`")
    st.markdown("**Source:** GSoC & LFX 2027 Guide by Vikas Patel")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []
    # Greeting
    st.session_state["messages"].append({
        "role": "assistant",
        "content": (
            "👋 Hi! I'm your GSoC & LFX 2027 guide assistant.\n\n"
            "I've read the full guide by Vikas Patel and can answer questions about:\n"
            "- 📅 Application timelines & deadlines\n"
            "- 🏢 Beginner, Medium & Advanced organisations\n"
            "- 💰 Stipends for India\n"
            "- 📝 How to write proposals\n"
            "- 🤝 How to talk to maintainers\n"
            "- 📊 RAG evaluation metrics\n\n"
            "What would you like to know?"
        )
    })

# Display chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])

# Handle quick question button presses
if "quick_input" in st.session_state:
    quick_q = st.session_state.pop("quick_input")
    st.session_state["messages"].append({"role": "user", "content": quick_q})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(quick_q)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking…"):
            answer, sources = ask_gemini(quick_q, store, st.session_state["messages"])
        st.markdown(answer)
        with st.expander("📄 Sources used from guide"):
            for c in sources:
                st.markdown(f"**Page {c['page']}** — _{c['text'][:200]}…_")
    st.session_state["messages"].append({"role": "assistant", "content": answer})
    st.rerun()

# Chat input
if user_input := st.chat_input("Ask anything about GSoC & LFX 2027…"):
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_input)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching the guide…"):
            answer, sources = ask_gemini(user_input, store, st.session_state["messages"])
        st.markdown(answer)
        with st.expander("📄 Sources used from guide"):
            for c in sources:
                st.markdown(f"**Page {c['page']}** — _{c['text'][:200]}…_")
    st.session_state["messages"].append({"role": "assistant", "content": answer})
