"""
rag/cli.py
==========
Command-line interface helpers.

Contains all the user-facing orchestration logic:
  - validate_api_key      — pre-flight check before any network calls
  - load_all_documents    — scan documents/ and ingest every supported file
  - print_retrieved_chunks — pretty-print retrieved chunks to the terminal
  - run_trap_test         — validate grounding with an out-of-corpus query
  - interactive_query_loop — the main REPL
"""

import sys

from rag.config import DOCUMENTS_DIR, SUPPORTED_EXTENSIONS, GEMINI_API_KEY
from rag.store import VectorStore


# ── Pre-flight validation ──────────────────────────────────────────────────────

def validate_api_key() -> None:
    """
    Ensure that GEMINI_API_KEY is set before making any API calls.
    Prints a helpful message and exits cleanly if the key is missing.
    """
    if not GEMINI_API_KEY:
        print(
            "\n❌  GEMINI_API_KEY is not set.\n"
            "    Steps to fix:\n"
            "      1. Copy .env.example → .env\n"
            "      2. Open .env and replace 'your_api_key_here' with your key\n"
            "      3. Get a free key at: https://aistudio.google.com/app/apikey\n"
        )
        sys.exit(1)


# ── Document ingestion ─────────────────────────────────────────────────────────

def load_all_documents(store: VectorStore) -> None:
    """
    Scan DOCUMENTS_DIR for supported files and ingest each one into
    the vector store.

    Exits with a helpful message if the directory doesn't exist or contains
    no supported files.

    Args:
        store: The VectorStore to ingest documents into.
    """
    if not DOCUMENTS_DIR.exists():
        print(
            f"\n⚠️   Directory '{DOCUMENTS_DIR}' not found.\n"
            "    Create it and add .txt or .pdf files, then re-run."
        )
        sys.exit(1)

    doc_files = [
        f for f in DOCUMENTS_DIR.iterdir()
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not doc_files:
        print(
            f"\n⚠️   No supported files found in '{DOCUMENTS_DIR}'.\n"
            f"    Add .txt or .pdf files and re-run."
        )
        sys.exit(1)

    print("\n── Ingesting Documents ──────────────────────────────────────")
    for doc_path in sorted(doc_files):
        store.add_document(str(doc_path))

    print(
        f"\n✅  Ingestion complete — "
        f"{store.document_count} document(s), "
        f"{store.total_chunks} total chunks in memory.\n"
    )


# ── Display helpers ────────────────────────────────────────────────────────────

def print_retrieved_chunks(top_chunks: list[tuple[str, float]]) -> None:
    """
    Print a clearly formatted panel showing every retrieved chunk and its
    cosine similarity score.

    This is the primary way to verify that the retrieval step is working:
    you can read the chunks and confirm the answer is sourced from them.

    Args:
        top_chunks: List of (chunk_text, similarity_score) tuples.
    """
    print("\n┌─ Retrieved Chunks " + "─" * 41 + "┐")
    for i, (chunk, score) in enumerate(top_chunks):
        # Truncate long chunks for display; full text still goes to the LLM.
        preview = chunk[:300] + "..." if len(chunk) > 300 else chunk
        print(f"│")
        print(f"│  [{i + 1}] similarity: {score:.4f}")
        print(f"│  {preview.replace(chr(10), ' ')}")
    print("│")
    print("└" + "─" * 60 + "┘\n")


# ── Trap test ──────────────────────────────────────────────────────────────────

#: A phrase that appears nowhere in any sample document.
#: A correctly grounded RAG system will refuse to answer.
#: If it answers with real facts, the pipeline is leaking training knowledge.
TRAP_QUERY: str = "What is the banana dependency?"


def run_trap_test(store: VectorStore) -> None:
    """
    Automatically run the banana dependency trap test.

    Sends a query about something completely absent from all loaded documents.
    A correctly grounded system will refuse to answer; a system leaking
    training data will fabricate a plausible-sounding response.

    Args:
        store: The populated VectorStore to query.
    """
    print("\n" + "═" * 60)
    print("  🍌  TRAP TEST — verifying retrieval grounding")
    print("═" * 60)
    print(f'  Query: "{TRAP_QUERY}"')
    print("  (This phrase is NOT in any loaded document)\n")

    answer, top_chunks = store.query(TRAP_QUERY)

    print_retrieved_chunks(top_chunks)
    print(f"💬  Answer:\n{answer}")
    print()

    # Heuristic pass/fail check
    grounding_phrases = [
        "does not contain",
        "not contain",
        "no information",
        "cannot find",
        "not mentioned",
        "not present",
        "don't know",
        "do not know",
    ]
    passed = any(phrase in answer.lower() for phrase in grounding_phrases)
    if passed:
        print("✅  PASS — model correctly refused to answer from training memory.")
    else:
        print("⚠️  REVIEW — model may have used outside knowledge. Check the answer above.")
    print("═" * 60 + "\n")


# ── Interactive query loop ─────────────────────────────────────────────────────

def interactive_query_loop(store: VectorStore) -> None:
    """
    Run a simple REPL that accepts user queries and prints Gemini's
    RAG-grounded answers alongside the retrieved chunks that produced them.

    Automatically runs the trap test once on startup to validate grounding.
    Type 'quit' or press Ctrl-C to exit.

    Args:
        store: The populated VectorStore to query.
    """
    # Auto-run the trap test once so grounding is validated before the user starts.
    run_trap_test(store)

    print("── Ask Questions ────────────────────────────────────────────")
    print("   Type your question and press Enter. Type 'quit' to exit.\n")

    while True:
        try:
            user_query = input("🔍  Query: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! 👋")
            break

        if not user_query:
            continue  # ignore empty input

        if user_query.lower() in {"quit", "exit", "q"}:
            print("\nGoodbye! 👋")
            break

        print("\n⏳  Retrieving context and generating answer...\n")

        answer, top_chunks = store.query(user_query)

        # Show the retrieved chunks so the user can verify grounding
        print_retrieved_chunks(top_chunks)

        print(f"💬  Answer:\n{answer}")
        print("\n" + "─" * 60 + "\n")
