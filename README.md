# Chat With Your Docs

A command-line RAG (Retrieval-Augmented Generation) tool that lets you ask
natural-language questions about a local folder of `.txt` and `.md` files.
Powered by **LangChain**, **OpenAI**, and **Chroma**.

---

## How it works

1. **Ingest** – your documents are loaded, split into overlapping chunks,
   embedded with OpenAI's `text-embedding-3-small` model, and stored in a
   local Chroma vector database (`.chroma_db/`). This step runs once; the
   database persists on disk.
2. **Chat** – each question is embedded, the most relevant chunks are
   retrieved, and `gpt-4o-mini` generates an answer grounded in those chunks.
   If the answer is not in the documents the tool says **"I don't know."**
   rather than making something up.

---

## Requirements

- Python 3.10 or newer
- An [OpenAI API key](https://platform.openai.com/api-keys)

---

## Setup

```bash
# 1. Enter the project directory
cd chat_with_docs

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your OpenAI API key
export OPENAI_API_KEY="sk-..."   # Windows: set OPENAI_API_KEY=sk-...
```

---

## Usage

### Step 1 — Ingest your documents

Point the tool at any folder containing `.txt` or `.md` files.
Sub-folders are scanned recursively.

```
python -m chat_with_docs ingest ./my_docs
```

Sample output:

```
Ingesting documents from: /home/alice/my_docs
--------------------------------------------------
  Loaded 8 file(s) from /home/alice/my_docs
  Split into 142 chunk(s)
  Stored 142 chunk(s) in '.chroma_db'
--------------------------------------------------
Done. 142 chunk(s) are ready for querying.
You can now run:  python -m chat_with_docs chat
```

> Re-running `ingest` replaces the previous database. You only need to
> re-ingest when your documents change.

### Step 2 — Start chatting

```
python -m chat_with_docs chat
```

Sample session:

    Loading vector store …
    Vector store loaded.  Type your question and press Enter.
    Type  'exit'  or  'quit'  (or press Ctrl-C) to stop.

    ============================================================

    You: What is the refund policy?

    Thinking …

    Assistant: Refunds are accepted within 30 days of purchase with a valid receipt.

    Sources:
      • my_docs/policies/returns.md
    ------------------------------------------------------------

    You: Who wrote the employee handbook?

    Thinking …

    Assistant: I don't know.

    ------------------------------------------------------------

    You: quit
    Goodbye!

Type `exit`, `quit`, or press **Ctrl-C** to end the session at any time.

---

## Project structure

    chat_with_docs/
    ├── chat_with_docs/
    │   ├── __init__.py
    │   ├── __main__.py   # CLI entry point (ingest / chat subcommands)
    │   ├── ingest.py     # Document loading, chunking, embedding, Chroma persistence
    │   └── rag.py        # Retrieval chain + DocChat wrapper
    ├── requirements.txt
    └── README.md

The vector database is stored in `.chroma_db/` in whatever directory you run
the tool from. Add `.chroma_db/` to `.gitignore` to avoid committing it.

---

## Error reference

| Situation | Message |
|---|---|
| `OPENAI_API_KEY` not set | `OPENAI_API_KEY environment variable is not set. Export it before running: export OPENAI_API_KEY='sk-...'` |
| `chat` run before `ingest` | `No ingested documents found. Run 'python -m chat_with_docs ingest <docs_folder>' first.` |
| Folder path doesn't exist | `Document folder not found: <path>. Please provide a valid path to a folder containing .txt or .md files.` |
| Folder contains no `.txt`/`.md` | `No .txt or .md files found in: <path>. Make sure the folder contains at least one supported file.` |

---

## Configuration

To change the model or retrieval settings, edit the constants at the top of
each module:

- `ingest.py` — `CHUNK_SIZE`, `CHUNK_OVERLAP`, `CHROMA_DIR`
- `rag.py` — `DocChat(model="gpt-4o-mini", k=4)` — pass different values
  when constructing `DocChat` directly, or expose them as CLI flags.
