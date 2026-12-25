"""
main.py
=======
Entry point for the Minimal RAG System.

Orchestrates the full pipeline:
  1. Validate the GEMINI_API_KEY.
  2. Initialise the google-genai Client.
  3. Ingest all documents from ./documents/.
  4. Start the interactive query loop.

Run with:
    python main.py
"""

from google import genai

from rag.config import GEMINI_API_KEY
from rag.store import VectorStore
from rag.cli import validate_api_key, load_all_documents, interactive_query_loop


def main() -> None:
    """Orchestrate the full RAG pipeline from startup to interactive loop."""
    print("=" * 60)
    print("  Minimal RAG System  —  Powered by Gemini")
    print("=" * 60)

    # 1. Validate the API key before making any network calls.
    validate_api_key()

    # 2. Create the google-genai Client (single entry point for all API calls).
    client = genai.Client(api_key=GEMINI_API_KEY)

    # 3. Ingest documents into the in-memory vector store.
    store = VectorStore(client)
    load_all_documents(store)

    # 4. Enter the interactive query loop.
    interactive_query_loop(store)


if __name__ == "__main__":
    main()
