"""
ingest.py – Load .txt and .md files from a folder, split them into chunks,
embed them with a local HuggingFace model, and persist the vectors to a
local Chroma store.

Run once per document folder:
    python -m chat_with_docs ingest <docs_folder>

No API key is needed for embeddings — the model runs entirely on your machine
and is downloaded automatically from HuggingFace Hub on first use.
"""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
CHROMA_DIR = ".chroma_db"   # persisted on disk next to where the CLI runs
COLLECTION_NAME = "docs"
CHUNK_SIZE = 1000            # characters per chunk
CHUNK_OVERLAP = 150          # overlap between consecutive chunks

# Default embedding model — fast, lightweight, great for RAG.
# Override by setting the EMBEDDING_MODEL environment variable.
# Other good options:
#   BAAI/bge-small-en-v1.5        (slightly better quality, same size)
#   BAAI/bge-base-en-v1.5         (higher quality, ~3× larger)
#   sentence-transformers/all-mpnet-base-v2  (strong general-purpose model)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return the HuggingFace embeddings instance, respecting env-var override."""
    model_name = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    print(f"  Embedding model: {model_name}  (runs locally, no API key needed)")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},   # change to "cuda" if you have a GPU
        encode_kwargs={"normalize_embeddings": True},  # cosine similarity works best
    )


def ingest_documents(docs_folder: str) -> int:
    """
    Ingest all .txt and .md files under *docs_folder* into the local Chroma
    vector store.  Returns the total number of chunks stored.

    Raises
    ------
    FileNotFoundError
        If *docs_folder* does not exist or contains no supported files.
    EnvironmentError
        If OPENAI_API_KEY is not set (still required for the chat model).
    """
    _require_openai_key()

    folder = Path(docs_folder).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Document folder not found: {folder}\n"
            "Please provide a valid path to a folder containing .txt or .md files."
        )

    # ---- Load documents ------------------------------------------------
    docs = []
    for glob, loader_cls in [
        ("**/*.txt", TextLoader),
        ("**/*.md", TextLoader),
    ]:
        loader = DirectoryLoader(
            str(folder),
            glob=glob,
            loader_cls=loader_cls,
            loader_kwargs={"autodetect_encoding": True},
            show_progress=False,
            use_multithreading=False,
            silent_errors=True,   # skip unreadable files instead of crashing
        )
        docs.extend(loader.load())

    if not docs:
        raise FileNotFoundError(
            f"No .txt or .md files found in: {folder}\n"
            "Make sure the folder contains at least one supported file."
        )

    print(f"  Loaded {len(docs)} file(s) from {folder}")

    # ---- Split into chunks ---------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,   # stores char offset in metadata for provenance
    )
    chunks = splitter.split_documents(docs)
    print(f"  Split into {len(chunks)} chunk(s)")

    # ---- Embed and store -----------------------------------------------
    embeddings = _get_embeddings()

    # Wipe any previous store so re-ingesting a folder is always clean
    import shutil
    if Path(CHROMA_DIR).exists():
        shutil.rmtree(CHROMA_DIR)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )

    print(f"  Stored {len(chunks)} chunk(s) in {CHROMA_DIR!r}")
    return len(chunks)


def load_vectorstore() -> Chroma:
    """
    Load the persisted Chroma vector store from disk.

    Raises
    ------
    RuntimeError
        If the store has not been created yet (ingest hasn't been run).
    EnvironmentError
        If OPENAI_API_KEY is not set.
    """
    _require_openai_key()

    if not Path(CHROMA_DIR).exists():
        raise RuntimeError(
            "No ingested documents found.\n"
            "Run  'python -m chat_with_docs ingest <docs_folder>'  first."
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def _require_openai_key() -> None:
    """Raise a clear error if OPENAI_API_KEY is absent (needed for the chat LLM)."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set.\n"
            "It is required for the chat model (embeddings run locally).\n"
            "Export it before running:\n"
            "  export OPENAI_API_KEY='sk-...'"
        )
