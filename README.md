# Minimal RAG System

A single-file, framework-free **Retrieval-Augmented Generation** pipeline powered by the **Gemini API**.

## Project Structure

```
[02] RAG/
├── venv/                   ← Python virtual environment (not committed to git)
├── documents/              ← Drop your .txt or .pdf files here
│   ├── ai_overview.txt     ← Sample document: AI concepts
│   └── python_intro.txt    ← Sample document: Python & libraries
├── rag_minimal.py          ← Complete RAG pipeline (single file)
├── requirements.txt        ← Python dependencies
├── .env.example            ← Template for your API key
└── README.md
```

## How It Works

```
Documents (.txt / .pdf)
        │
        ▼
   chunk_text()          → overlapping text chunks
        │
        ▼
   embed_chunks()        → Gemini Embeddings API → float vectors
        │
        ▼
   VectorStore           → in-memory lists (chunks + embeddings)
        │
   User Query
        │
        ▼
   embed_query()         → query embedding vector
        │
        ▼
   cosine_similarity()   → score every chunk
        │
        ▼
   retrieve_top_k()      → top-3 most relevant chunks
        │
        ▼
   build_rag_prompt()    → inject chunks as context
        │
        ▼
   generate_answer()     → Gemini generation model → final answer
```

## Quick Start

### 1. Set up environment

```powershell
# Activate the virtual environment
.\venv\Scripts\Activate.ps1

# (Already installed, but for reference)
pip install -r requirements.txt
```

### 2. Configure API Key

```powershell
# Copy the example env file
Copy-Item .env.example .env

# Open .env and replace 'your_api_key_here' with your Gemini API key
# Get a free key at: https://aistudio.google.com/app/apikey
notepad .env
```

### 3. Add your documents

Drop any `.txt` or `.pdf` files into the `documents/` folder.
Two sample documents are already included to get you started.

### 4. Run

```powershell
python rag_minimal.py
```

## Configuration

Edit the constants at the top of `rag_minimal.py`:

| Constant | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `600` | Max characters per chunk |
| `CHUNK_OVERLAP` | `80` | Overlap between chunks |
| `TOP_K` | `3` | Chunks retrieved per query |
| `EMBEDDING_MODEL` | `text-embedding-004` | Gemini embedding model |
| `GENERATION_MODEL` | `gemini-2.0-flash` | Gemini generation model |

## Dependencies

| Package | Purpose |
|---|---|
| `google-generativeai` | Gemini API (embeddings + generation) |
| `numpy` | Cosine similarity computation |
| `PyPDF2` | PDF text extraction |
| `python-dotenv` | Load `GEMINI_API_KEY` from `.env` |
