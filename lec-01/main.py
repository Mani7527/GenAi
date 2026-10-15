import json
import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

# 1. Load environment variables from the .env file
load_dotenv()

# 2. Retrieve the Gemini API key from environment
API_KEY = os.getenv("GEMINI_API_KEY")

# 3. Check if the API key is missing or is just a placeholder
if not API_KEY or API_KEY.strip() == "" or API_KEY == "your_gemini_api_key_here":
    print("\n❌ Error: GEMINI_API_KEY is missing!")
    print("Please open the .env file and set your Gemini API key like this:")
    print("GEMINI_API_KEY=AIzaSy...\n")
    sys.exit(1)

# 4. Initialize the Gemini client
try:
    client = genai.Client(api_key=API_KEY)
except Exception as init_error:
    print(f"\n❌ Error initializing Gemini client: {init_error}\n")
    sys.exit(1)

# Ultra-fast model for instant 1-line responses (with fallback)
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.5-flash"

# Comprehensive system instruction:
# - Can answer any topic (science, coding, astronomy, general knowledge)
# - Politely clarifies false premises or misconceptions
# - Strictly 1 line answer
# - Pure JSON: {"answer": "..."}
SYSTEM_INSTRUCTION = (
    "You are a knowledgeable and fast AI Tutor with deep knowledge across all subjects: "
    "science, astronomy, history, geography, programming, and general facts. "
    "Answer any question accurately in simple terms. "
    "If the question contains a misconception (e.g. asking why the sun revolves around the moon), "
    "politely clarify the reality in your answer. "
    "Your answer MUST be strictly ONE concise line. "
    "Return the answer strictly in JSON format matching: {\"answer\": \"<your one-line answer>\"}."
)


def ask_ai_tutor(question: str) -> str:
    """Sends the question to Gemini and returns the JSON answer string."""
    for model_name in [PRIMARY_MODEL, FALLBACK_MODEL]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                ),
            )

            raw_text = response.text.strip()

            # Parse and re-dump to ensure valid JSON formatting
            parsed_json = json.loads(raw_text)
            return json.dumps(parsed_json)
        except json.JSONDecodeError:
            return json.dumps({"answer": raw_text})
        except Exception:
            # If the primary model encounters a temporary issue, try the fallback model
            if model_name == FALLBACK_MODEL:
                raise


def main():
    print("=" * 60)
    print("🎓 AI TUTOR (Fast General Knowledge & Coding Assistant)")
    print("Ask any question on science, coding, or general facts.")
    print("Receive a quick 1-line JSON response.")
    print("Type 'exit' to quit.")
    print("=" * 60)

    while True:
        try:
            # Take user question from terminal
            user_question = input("\nYour Question: ").strip()

            # Skip empty inputs
            if not user_question:
                continue

            # Exit condition
            if user_question.lower() in ["exit", "quit"]:
                print("Exiting AI Tutor. Goodbye! 👋")
                break

            # Show instant visual feedback so user knows AI is working
            print("⏳ Thinking...", end="\r", flush=True)

            # Fetch answer from Gemini
            answer_json = ask_ai_tutor(user_question)

            # Clear the loading text and print the answer
            print(f"AI Tutor: {answer_json}          ")

        except KeyboardInterrupt:
            print("\n\nExiting AI Tutor. Goodbye! 👋")
            break
        except APIError as api_error:
            if "RESOURCE_EXHAUSTED" in str(api_error) or api_error.code == 429:
                print("\n⚠️ Rate limit reached (free tier quota). Please wait 10-15 seconds and try again.")
            else:
                print(f"\n❌ Gemini API Error: {api_error.message}")
        except Exception as error:
            print(f"\n❌ Error: {error}")


if __name__ == "__main__":
    main()
