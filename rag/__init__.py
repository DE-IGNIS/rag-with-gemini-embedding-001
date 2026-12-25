"""
rag/__init__.py
===============
Public API surface for the `rag` package.

Importing `rag` directly exposes the most commonly used symbols so that
library consumers (e.g. notebooks, integrations) don't need to know the
internal module layout.

Example usage::

    from rag import VectorStore
    from google import genai

    client = genai.Client(api_key="...")
    store  = VectorStore(client)
    store.add_document("documents/my_file.txt")
    answer, chunks = store.query("What is the main topic?")
"""

from rag.store import VectorStore
from rag.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    DOCUMENTS_DIR,
    SUPPORTED_EXTENSIONS,
)

__all__ = [
    # Core class
    "VectorStore",
    # Config constants
    "GEMINI_API_KEY",
    "EMBEDDING_MODEL",
    "GENERATION_MODEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "DOCUMENTS_DIR",
    "SUPPORTED_EXTENSIONS",
]
