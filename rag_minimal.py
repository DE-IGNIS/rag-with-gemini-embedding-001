"""
rag_minimal.py
==============
Minimal Retrieval-Augmented Generation (RAG) System
-----------------------------------------------------
A single-file, framework-free implementation of the core RAG pipeline:

  1. Load & preprocess documents (.txt / .pdf)
  2. Split text into overlapping chunks
  3. Embed chunks via the Gemini Embeddings API
  4. Store embeddings in-memory (plain Python lists — no external DB)
  5. Accept a user query → embed → cosine similarity search
  6. Retrieve top-k most relevant chunks
  7. Inject context into a prompt → Gemini generates the final answer

Tech Stack:
  - Python 3.10+
  - google-genai         (Gemini API — new unified SDK)
  - numpy                (cosine similarity)
  - PyPDF2               (optional — PDF text extraction)
  - python-dotenv        (optional — loads .env for GEMINI_API_KEY)

Usage:
  1. Add .txt or .pdf files to ./documents/
  2. Copy .env.example → .env and set GEMINI_API_KEY
  3. python rag_minimal.py
"""

import os
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from google import genai
from google.genai import types

# Load environment variables from a .env file if python-dotenv is installed.
# This is optional — the key can also be set as a shell environment variable.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; rely on the OS environment

# ──────────────────────────────────────────────────────────────────────────────
# Configuration — tweak these constants to adjust pipeline behaviour
# ──────────────────────────────────────────────────────────────────────────────

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# Gemini model names
EMBEDDING_MODEL: str = "gemini-embedding-001"           # best-in-class embedding model
GENERATION_MODEL: str = "gemini-3.5-flash-lite"           # fast, capable generation model

# Chunking parameters
CHUNK_SIZE: int = 600     # max characters per chunk
CHUNK_OVERLAP: int = 80   # characters of overlap between consecutive chunks

# Retrieval parameter
TOP_K: int = 3            # number of top chunks to retrieve per query

# Path to the folder that holds user documents
DOCUMENTS_DIR: Path = Path("documents")

# Supported file extensions
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".txt", ".pdf")

# Module-level Client instance — initialised in main() after API key validation.
# All API functions (embed_chunks, embed_query, generate_answer) reference this.
_client: genai.Client | None = None


# ──────────────────────────────────────────────────────────────────────────────
# Section 1: Document Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_text_file(path: str) -> str:
    """Read plain text from a .txt file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def load_pdf_file(path: str) -> str:
    """
    Extract text from every page of a PDF using PyPDF2.
    Falls back to an ImportError message if PyPDF2 is not installed.
    """
    try:
        import PyPDF2  # noqa: PLC0415 (local import is intentional)
    except ImportError:
        raise ImportError(
            "PyPDF2 is required to read PDF files.\n"
            "Install it with:  pip install PyPDF2"
        )

    pages: list[str] = []
    with open(path, "rb") as fh:
        reader = PyPDF2.PdfReader(fh)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pages.append(page_text)

    return "\n".join(pages)


def load_document(path: str) -> str:
    """
    Dispatch to the correct loader based on file extension.
    Returns the full raw text of the document.
    """
    extension = Path(path).suffix.lower()

    if extension == ".txt":
        return load_text_file(path)
    elif extension == ".pdf":
        return load_pdf_file(path)
    else:
        raise ValueError(
            f"Unsupported file type '{extension}'. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Section 2: Text Chunking
# ──────────────────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split `text` into overlapping chunks of at most `chunk_size` characters.

    Strategy:
      - Normalise whitespace so the text is a single clean string.
      - Slide a window of `chunk_size` characters forward.
      - At each boundary try to break at the last sentence-ending period,
        then fall back to the last space, then perform a hard cut.
      - Slide the start of the next window back by `overlap` characters
        so consecutive chunks share context.

    Returns a list of non-empty chunk strings.
    """
    # Collapse all whitespace sequences (newlines, tabs, multiple spaces) to a
    # single space, then strip leading/trailing whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    chunks: list[str] = []
    start: int = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            # We've reached the final segment — take whatever remains.
            final_chunk = text[start:].strip()
            if final_chunk:
                chunks.append(final_chunk)
            break

        # Prefer a sentence boundary (period) inside the window.
        boundary = text.rfind(".", start, end)

        if boundary <= start:
            # No sentence boundary — fall back to the last word boundary (space).
            boundary = text.rfind(" ", start, end)

        if boundary <= start:
            # No word boundary either — perform a hard cut at `end`.
            boundary = end - 1

        chunk = text[start : boundary + 1].strip()
        if chunk:
            chunks.append(chunk)

        # Advance the window, stepping back by `overlap` so chunks share context.
        start = boundary + 1 - overlap

    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# Section 3: Embeddings
# ──────────────────────────────────────────────────────────────────────────────

def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """
    Generate document-side embeddings for a list of text chunks.

    Uses task_type="RETRIEVAL_DOCUMENT" so the Gemini embedding model
    optimises the vectors for asymmetric retrieval (document side).

    Returns a list of embedding vectors (each a list of floats).
    """
    embeddings: list[list[float]] = []

    for chunk in chunks:
        response = _client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=chunk,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        embeddings.append(response.embeddings[0].values)

    return embeddings


def embed_query(query: str) -> list[float]:
    """
    Generate a query-side embedding for the user's input.

    Uses task_type="RETRIEVAL_QUERY" so the model optimises the vector
    for matching against document-side embeddings.
    """
    response = _client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values


# ──────────────────────────────────────────────────────────────────────────────
# Section 4: Cosine Similarity & Retrieval
# ──────────────────────────────────────────────────────────────────────────────

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute the cosine similarity between two embedding vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns a float in [-1, 1]; higher means more semantically similar.
    Returns 0.0 if either vector has zero magnitude (degenerate case).
    """
    a = np.array(vec_a, dtype=np.float64)
    b = np.array(vec_b, dtype=np.float64)

    dot_product = np.dot(a, b)
    magnitude = np.linalg.norm(a) * np.linalg.norm(b)

    if magnitude == 0.0:
        return 0.0

    return float(dot_product / magnitude)


def retrieve_top_k(
    query_embedding: list[float],
    chunk_embeddings: list[list[float]],
    chunks: list[str],
    k: int = TOP_K,
) -> list[tuple[str, float]]:
    """
    Score every stored chunk against the query embedding using cosine
    similarity, then return the `k` highest-scoring (chunk, score) pairs
    sorted in descending order.
    """
    scored_chunks: list[tuple[str, float]] = [
        (chunk, cosine_similarity(query_embedding, emb))
        for chunk, emb in zip(chunks, chunk_embeddings)
    ]

    # Sort descending by similarity score and return the top k.
    scored_chunks.sort(key=lambda pair: pair[1], reverse=True)
    return scored_chunks[:k]


# ──────────────────────────────────────────────────────────────────────────────
# Section 5: Prompt Construction & Answer Generation
# ──────────────────────────────────────────────────────────────────────────────

def build_rag_prompt(query: str, top_chunks: list[tuple[str, float]]) -> str:
    """
    Construct the final prompt with a strict grounding instruction.

    The system preamble explicitly forbids the model from drawing on any
    knowledge outside the provided context blocks. A required SOURCES line
    forces it to cite which context(s) it used, making grounding auditable.
    """
    formatted_chunks = "\n\n---\n\n".join(
        f"[Context {i + 1} | similarity: {score:.4f}]\n{chunk}"
        for i, (chunk, score) in enumerate(top_chunks)
    )

    prompt = (
        # ── Strict grounding rule ──────────────────────────────────────────
        "SYSTEM: You are a document-grounded QA assistant operating under "
        "strict retrieval-only mode.\n"
        "\n"
        "RULES (you MUST follow every rule):\n"
        "  1. Answer using ONLY the text inside the === RETRIEVED CONTEXT === block below.\n"
        "  2. Do NOT use any knowledge from your training data or memory.\n"
        "  3. If the context does not contain enough information to answer, "
        "respond EXACTLY with: \"The provided context does not contain "
        "information about this topic.\"\n"
        "  4. Never guess, infer, or hallucinate facts not present in the context.\n"
        "  5. End every answer with a SOURCES line listing which Context number(s) "
        "you drew from (e.g. SOURCES: Context 1, Context 3).\n"
        "\n"
        # ── Retrieved context ─────────────────────────────────────────────
        "=== RETRIEVED CONTEXT ===\n"
        f"{formatted_chunks}\n\n"
        # ── User question ─────────────────────────────────────────────────
        "=== USER QUESTION ===\n"
        f"{query}\n\n"
        "=== YOUR ANSWER ==="
    )

    return prompt


def generate_answer(prompt: str) -> str:
    """
    Send the constructed prompt to the Gemini generation model and
    return the model's response as a plain string.
    """
    response = _client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    return response.text.strip()


# ──────────────────────────────────────────────────────────────────────────────
# Section 6: In-Memory Vector Store
# ──────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """
    Lightweight in-memory store for document chunks and their embeddings.

    All data is held in plain Python lists — no external vector database,
    no ORM, no persistence layer. This keeps the implementation transparent
    and easy to reason about.

    Attributes:
        chunks      : Raw text of each stored chunk.
        embeddings  : Corresponding embedding vector for each chunk.
        sources     : File path from which each chunk originated.
    """

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.embeddings: list[list[float]] = []
        self.sources: list[str] = []

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def add_document(self, path: str) -> int:
        """
        Full ingestion pipeline for a single document:
          1. Load raw text from disk.
          2. Split into overlapping chunks.
          3. Embed each chunk via the Gemini API.
          4. Append chunks, embeddings, and source path to internal lists.

        Returns the number of chunks created from this document.
        """
        print(f"\n  📄 Loading  : {path}")

        raw_text = load_document(path)

        chunks = chunk_text(raw_text)
        print(f"     Chunks   : {len(chunks)}")

        print(f"     Embedding: ", end="", flush=True)
        embeddings = embed_chunks(chunks)
        print("done ✓")

        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)
        self.sources.extend([path] * len(chunks))

        return len(chunks)

    # ── Query ──────────────────────────────────────────────────────────────────

    def query(self, user_query: str, k: int = TOP_K) -> tuple[str, list[tuple[str, float]]]:
        """
        End-to-end RAG query pipeline:
          1. Embed the user query.
          2. Retrieve the top-k most similar chunks via cosine similarity.
          3. Build a prompt that injects those chunks as context.
          4. Call the Gemini generation model and return the answer.

        Returns:
            A (answer, top_chunks) tuple so the caller can inspect exactly
            which chunks were used to ground the response.
        """
        if not self.chunks:
            return "⚠️  No documents are loaded. Add .txt or .pdf files to ./documents/", []

        # Step 1 — embed the query
        query_embedding = embed_query(user_query)

        # Step 2 — retrieve top-k chunks
        top_chunks = retrieve_top_k(query_embedding, self.embeddings, self.chunks, k=k)

        # Step 3 — build prompt with context
        prompt = build_rag_prompt(user_query, top_chunks)

        # Step 4 — generate answer
        answer = generate_answer(prompt)

        return answer, top_chunks

    # ── Stats ──────────────────────────────────────────────────────────────────

    @property
    def total_chunks(self) -> int:
        """Total number of chunks currently stored."""
        return len(self.chunks)

    @property
    def document_count(self) -> int:
        """Number of unique source documents ingested."""
        return len(set(self.sources))


# ──────────────────────────────────────────────────────────────────────────────
# Section 7: Entry Point
# ──────────────────────────────────────────────────────────────────────────────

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


def load_all_documents(store: VectorStore) -> None:
    """
    Scan DOCUMENTS_DIR for supported files and ingest each one into
    the vector store. Exits with a helpful message if no files are found.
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


# ─── Validation helpers ────────────────────────────────────────────────────────

TRAP_QUERY: str = "What is the banana dependency?"
"""
Trap test query — this phrase appears nowhere in any sample document.
Gemini MUST respond that it cannot find this in the context.
If it answers with real facts, the pipeline is leaking training knowledge.
"""


def print_retrieved_chunks(top_chunks: list[tuple[str, float]]) -> None:
    """
    Print a clearly formatted panel showing every chunk that was retrieved
    and the cosine similarity score that ranked it.

    This is the primary way to verify that the retrieval step is working:
    you can read the chunks and confirm the answer is sourced from them.
    """
    print("\n┌─ Retrieved Chunks " + "─" * 41 + "┐")
    for i, (chunk, score) in enumerate(top_chunks):
        # Truncate long chunks for display; full text goes to the LLM
        preview = chunk[:300] + "..." if len(chunk) > 300 else chunk
        print(f"│")
        print(f"│  [{i + 1}] similarity: {score:.4f}")
        print(f"│  {preview.replace(chr(10), ' ')}")
    print("│")
    print("└" + "─" * 60 + "┘\n")


def run_trap_test(store: VectorStore) -> None:
    """
    Automatically run the banana dependency trap test.

    Sends a query about something completely absent from all loaded documents.
    A correctly grounded RAG system will refuse to answer; a system leaking
    training data will fabricate a plausible-sounding response.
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


def interactive_query_loop(store: VectorStore) -> None:
    """
    Run a simple REPL that accepts user queries and prints Gemini's
    RAG-grounded answers alongside the retrieved chunks that produced them.
    Type 'quit' or press Ctrl-C to exit.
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


def main() -> None:
    """
    Orchestrates the full RAG pipeline:
      1. Validate API key.
      2. Initialise the google-genai Client.
      3. Ingest all documents from ./documents/.
      4. Start the interactive query loop.
    """
    global _client

    print("=" * 60)
    print("  Minimal RAG System  —  Powered by Gemini")
    print("=" * 60)

    # 1. Validate the API key before making any network calls.
    validate_api_key()

    # 2. Create the google-genai Client (single entry point for all API calls).
    _client = genai.Client(api_key=GEMINI_API_KEY)

    # 3. Ingest documents into the in-memory vector store.
    store = VectorStore()
    load_all_documents(store)

    # 4. Enter the interactive query loop.
    interactive_query_loop(store)


if __name__ == "__main__":
    main()
