"""
rag/config.py
=============
Central configuration for the minimal-RAG pipeline.

All tunable constants live here so that every other module imports from a
single authoritative source.  Edit this file to change model names, chunking
parameters, retrieval depth, or the documents directory.
"""

import os
from pathlib import Path

# ── Environment ────────────────────────────────────────────────────────────────
# Load .env if python-dotenv is available; falls back to OS environment silently.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── API credentials ────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ── Model names ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = "gemini-embedding-001"   # best-in-class embedding model
GENERATION_MODEL: str = "gemini-3.5-flash-lite" # fast, capable generation model

# ── Chunking parameters ────────────────────────────────────────────────────────
CHUNK_SIZE: int = 600    # maximum characters per chunk
CHUNK_OVERLAP: int = 80  # characters of overlap between consecutive chunks

# ── Retrieval parameter ────────────────────────────────────────────────────────
TOP_K: int = 3           # number of top chunks to retrieve per query

# ── File system ────────────────────────────────────────────────────────────────
DOCUMENTS_DIR: Path = Path("documents")
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".txt", ".pdf")
