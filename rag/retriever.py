"""
rag/retriever.py
================
Cosine-similarity scoring and top-k retrieval.

These are pure functions that operate entirely on Python lists and numpy arrays —
no API calls, no I/O.  That makes them the easiest part of the pipeline to
unit-test and benchmark independently.
"""

import numpy as np

from rag.config import TOP_K


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute the cosine similarity between two embedding vectors.

    Formula:
        cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector.

    Returns:
        A float in [-1, 1]; higher values indicate greater semantic similarity.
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
    Score every stored chunk against the query embedding and return the top-k.

    Args:
        query_embedding:  Embedding vector for the user's query.
        chunk_embeddings: Embedding vectors for all stored chunks.
        chunks:           Raw text of each stored chunk (parallel to chunk_embeddings).
        k:                Number of top results to return.

    Returns:
        A list of (chunk_text, similarity_score) tuples sorted by descending score,
        at most `k` items long.
    """
    scored_chunks: list[tuple[str, float]] = [
        (chunk, cosine_similarity(query_embedding, emb))
        for chunk, emb in zip(chunks, chunk_embeddings)
    ]

    # Sort descending by similarity score and return the top k.
    scored_chunks.sort(key=lambda pair: pair[1], reverse=True)
    return scored_chunks[:k]
