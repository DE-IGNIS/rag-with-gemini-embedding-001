"""
rag/generator.py
================
Prompt construction and answer generation.

`build_rag_prompt` assembles the strict retrieval-only prompt that grounds
the model's answer in the retrieved context.

`generate_answer` sends that prompt to the Gemini generation model and
returns the response as a plain string.

The `client` argument is a `google.genai.Client` instance injected from
`main()` — no module-level globals.
"""

from google import genai

from rag.config import GENERATION_MODEL


def build_rag_prompt(query: str, top_chunks: list[tuple[str, float]]) -> str:
    """
    Construct the final RAG prompt with a strict grounding instruction.

    The system preamble explicitly forbids the model from drawing on any
    knowledge outside the provided context blocks.  A required SOURCES line
    forces it to cite which context(s) it used, making grounding auditable.

    Args:
        query:      The user's natural language question.
        top_chunks: List of (chunk_text, similarity_score) tuples from retrieval.

    Returns:
        A fully formatted prompt string ready to be sent to the generation model.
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
        'respond EXACTLY with: "The provided context does not contain '
        'information about this topic."\n'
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


def generate_answer(client: genai.Client, prompt: str) -> str:
    """
    Send the constructed prompt to the Gemini generation model.

    Args:
        client: Initialised google-genai Client.
        prompt: The fully formatted RAG prompt from `build_rag_prompt`.

    Returns:
        The model's response as a plain, stripped string.
    """
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    return response.text.strip()
