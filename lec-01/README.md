# 🎓 AI Tutor (Simple Python Project)

A beginner-friendly terminal AI Tutor built in pure Python. It connects directly to Google's Gemini API, accepts any question (coding, science, world facts, astronomy), and returns a lightning-fast, **one-line answer formatted as JSON** (`{"answer": "..."}`).

---

## 📁 Project Structure

```text
lec-01/
├── .env                # Stores your private Gemini API key
├── .env.example        # Template showing how .env should look
├── .gitignore          # Prevents venv and secret files from being uploaded
├── requirements.txt    # Minimal dependencies needed (google-genai, python-dotenv)
├── main.py             # Main Python application
└── README.md           # Instructions and documentation
```

---

## 🚀 Getting Started

Follow these steps to run the AI Tutor on your computer:

### 1. Open Terminal and Navigate to Project Folder
```bash
cd "/Users/manikeskumar/Desktop/gen ai/lec-01"
```

### 2. Activate the Virtual Environment
```bash
source venv/bin/activate
```

### 3. Run the Project
```bash
python main.py
```

---

## 💡 What's New & Fast

1. **Ultra-Fast Engine (`gemini-3.5-flash-lite`)**: Delivers responses in ~1 second.
2. **Instant Status Feedback (`⏳ Thinking...`)**: You immediately see that your request is being processed.
3. **Broad General Knowledge**: Handles science, astronomy, programming, and corrects false premises (e.g. *"Why does the sun revolve around the moon?"*).
4. **Structured JSON Output**: Guarantees replies in `{"answer": "<one line>"}` format.
5. **Rate-Limit Handling**: Gives a friendly message if the free-tier quota is briefly reached.
