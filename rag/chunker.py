"""
rag/chunker.py
==============
Text chunking utilities.

Splits a long string into overlapping chunks that respect natural language
boundaries (sentence → word → hard cut), making each chunk a coherent,
self-contained passage suitable for embedding.
"""

import re

from rag.config import CHUNK_SIZE, CHUNK_OVERLAP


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
      - At each boundary prefer the last sentence-ending period,
        then fall back to the last space, then perform a hard cut.
      - Step the window back by `overlap` characters so consecutive chunks
        share context.

    Args:
        text:       The raw document text to split.
        chunk_size: Maximum number of characters per chunk.
        overlap:    Number of trailing characters to repeat in the next chunk.

    Returns:
        A list of non-empty chunk strings.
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
