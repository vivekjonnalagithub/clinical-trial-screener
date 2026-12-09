"""Quick setup check: confirms keys load and each service answers.

Never prints the keys themselves. Run with:  python check_setup.py
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def check_env() -> bool:
    ok = True
    for name in ["GEMINI_API_KEY", "LANGSMITH_API_KEY", "EMAIL_TO"]:
        value = os.getenv(name, "")
        if not value or value.startswith("your-"):
            print(f"[FAIL] {name} is missing or still a placeholder in .env")
            ok = False
        else:
            print(f"[ OK ] {name} is set")
    return ok


def check_gemini() -> bool:
    from google import genai

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    try:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        reply = client.models.generate_content(
            model=model, contents="Reply with exactly the word: ready"
        )
        print(f"[ OK ] Gemini ({model}) answered: {reply.text.strip()!r}")
        return True
    except Exception as exc:  # show the error type, never the key
        print(f"[FAIL] Gemini ({model}): {type(exc).__name__}: {str(exc)[:300]}")
        return False


def check_langsmith() -> bool:
    from langsmith import Client

    try:
        client = Client()
        projects = list(client.list_projects(limit=5))
        print(f"[ OK ] LangSmith connected ({len(projects)} project(s) visible)")
        return True
    except Exception as exc:
        print(f"[FAIL] LangSmith: {type(exc).__name__}: {str(exc)[:300]}")
        return False


if __name__ == "__main__":
    results = [check_env(), check_gemini(), check_langsmith()]
    print("\nAll checks passed." if all(results) else "\nSome checks failed.")
    sys.exit(0 if all(results) else 1)
