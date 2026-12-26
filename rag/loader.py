"""
rag/loader.py
=============
Document loading utilities.

Provides loaders for each supported file type and a dispatcher that selects
the correct one based on the file extension.

Supported types:
  - .txt  — plain UTF-8 text
  - .pdf  — PDF text extraction via PyPDF2 (optional dependency)
"""

from pathlib import Path
from rag.config import SUPPORTED_EXTENSIONS


# ── Per-format loaders ─────────────────────────────────────────────────────────

def load_text_file(path: str) -> str:
    """Read plain text from a .txt file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def load_pdf_file(path: str) -> str:
    """
    Extract text from every page of a PDF using PyPDF2.

    Raises:
        ImportError: if PyPDF2 is not installed.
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


# ── Dispatcher ─────────────────────────────────────────────────────────────────

def load_document(path: str) -> str:
    """
    Dispatch to the correct loader based on the file extension.

    Args:
        path: Absolute or relative path to the document.

    Returns:
        The full raw text content of the document.

    Raises:
        ValueError: if the file extension is not in SUPPORTED_EXTENSIONS.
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
