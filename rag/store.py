"""
rag/store.py
============
In-memory vector store.

VectorStore is the central orchestrator for the RAG pipeline:
  - Ingestion: load → chunk → embed → store
  - Query:     embed query → retrieve top-k → build prompt → generate answer

All data is held in plain Python lists — no external vector database, no ORM,
no persistence layer.  This keeps the implementation transparent and easy to
reason about.
"""

from google import genai

from rag.config import TOP_K
from rag.loader import load_document
from rag.chunker import chunk_text
from rag.embedder import embed_chunks, embed_query
from rag.retriever import retrieve_top_k
from rag.generator import build_rag_prompt, generate_answer


class VectorStore:
    """
    Lightweight in-memory store for document chunks and their embeddings.

    Attributes:
        chunks     : Raw text of each stored chunk.
        embeddings : Corresponding embedding vector for each chunk.
        sources    : File path from which each chunk originated.
    """

    def __init__(self, client: genai.Client) -> None:
        """
        Args:
            client: An initialised google-genai Client used for all API calls.
        """
        self._client = client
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

        Args:
            path: Absolute or relative path to the document file.

        Returns:
            The number of chunks created from this document.
        """
        print(f"\n  📄 Loading  : {path}")

        raw_text = load_document(path)

        chunks = chunk_text(raw_text)
        print(f"     Chunks   : {len(chunks)}")

        print(f"     Embedding: ", end="", flush=True)
        embeddings = embed_chunks(self._client, chunks)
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
          3. Build a grounded prompt that injects those chunks as context.
          4. Call the Gemini generation model and return the answer.

        Args:
            user_query: The user's natural language question.
            k:          Number of top chunks to retrieve.

        Returns:
            A (answer, top_chunks) tuple.  `top_chunks` is a list of
            (chunk_text, similarity_score) pairs so the caller can inspect
            exactly which chunks grounded the response.
        """
        if not self.chunks:
            return "⚠️  No documents are loaded. Add .txt or .pdf files to ./documents/", []

        # Step 1 — embed the query
        query_embedding = embed_query(self._client, user_query)

        # Step 2 — retrieve top-k chunks
        top_chunks = retrieve_top_k(query_embedding, self.embeddings, self.chunks, k=k)

        # Step 3 — build prompt with context
        prompt = build_rag_prompt(user_query, top_chunks)

        # Step 4 — generate answer
        answer = generate_answer(self._client, prompt)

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
