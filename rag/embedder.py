"""
rag/embedder.py
===============
Gemini embedding utilities.

Provides two functions — one for the document side of retrieval and one for
the query side.  Using the correct task_type for each ensures the embedding
model optimises vectors for asymmetric (document ↔ query) retrieval.

The `client` argument is a `google.genai.Client` instance created in `main()`
and injected here.  This avoids module-level globals and makes the functions
straightforward to test or mock.
"""

from google import genai
from google.genai import types

from rag.config import EMBEDDING_MODEL


def embed_chunks(client: genai.Client, chunks: list[str]) -> list[list[float]]:
    """
    Generate document-side embeddings for a list of text chunks.

    Uses task_type="RETRIEVAL_DOCUMENT" so the model optimises each vector
    for being retrieved against a query vector.

    Args:
        client: Initialised google-genai Client.
        chunks: List of text chunks to embed.

    Returns:
        A list of embedding vectors (each a list of floats), one per chunk.
    """
    embeddings: list[list[float]] = []

    for chunk in chunks:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=chunk,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        embeddings.append(response.embeddings[0].values)

    return embeddings


def embed_query(client: genai.Client, query: str) -> list[float]:
    """
    Generate a query-side embedding for the user's input.

    Uses task_type="RETRIEVAL_QUERY" so the model optimises the vector
    for matching against document-side embeddings.

    Args:
        client: Initialised google-genai Client.
        query:  The user's natural language question.

    Returns:
        A single embedding vector (list of floats).
    """
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values
