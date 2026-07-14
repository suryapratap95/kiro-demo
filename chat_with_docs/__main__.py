"""
__main__.py – CLI entrypoint for "Chat With Your Docs".

Usage
-----
Ingest a folder of documents (run once):
    python -m chat_with_docs ingest <docs_folder>

Start the interactive chat loop:
    python -m chat_with_docs chat

Show help:
    python -m chat_with_docs --help
"""

from __future__ import annotations

import argparse
import sys
import textwrap


# ------------------------------------------------------------------
# Subcommand handlers
# ------------------------------------------------------------------

def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest documents and store vectors on disk."""
    from .ingest import ingest_documents

    print(f"\nIngesting documents from: {args.folder}")
    print("-" * 50)
    try:
        n_chunks = ingest_documents(args.folder)
        print("-" * 50)
        print(f"Done. {n_chunks} chunk(s) are ready for querying.")
        print("You can now run:  python -m chat_with_docs chat\n")
    except (FileNotFoundError, EnvironmentError) as exc:
        _die(str(exc))


def cmd_chat(args: argparse.Namespace) -> None:
    """Start an interactive chat session against the ingested documents."""
    from .rag import DocChat

    print("\nLoading vector store …")
    try:
        bot = DocChat()
    except (RuntimeError, EnvironmentError) as exc:
        _die(str(exc))

    print("Vector store loaded.  Type your question and press Enter.")
    print("Type  'exit'  or  'quit'  (or press Ctrl-C) to stop.\n")
    print("=" * 60)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        print("\nThinking …\n")
        try:
            result = bot.ask(question)
        except Exception as exc:           # noqa: BLE001 – surface API errors cleanly
            print(f"[Error] {exc}")
            continue

        # ---- Answer ------------------------------------------------
        answer = result["answer"]
        print(f"Assistant: {answer}")

        # ---- Sources -----------------------------------------------
        sources = result["sources"]
        if sources:
            print("\nSources:")
            for src in sources:
                print(f"  • {src}")

        print("-" * 60)


# ------------------------------------------------------------------
# Argument parser
# ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chat_with_docs",
        description="Chat with your local .txt and .md files using RAG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            Examples:
              # Step 1 – ingest your docs folder
              python -m chat_with_docs ingest ./my_docs

              # Step 2 – ask questions interactively
              python -m chat_with_docs chat
            """
        ),
    )

    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    # ---- ingest ----
    p_ingest = sub.add_parser(
        "ingest",
        help="Load, chunk, embed, and store documents from a folder.",
    )
    p_ingest.add_argument(
        "folder",
        metavar="<docs_folder>",
        help="Path to the folder containing .txt and .md files.",
    )
    p_ingest.set_defaults(func=cmd_ingest)

    # ---- chat ----
    p_chat = sub.add_parser(
        "chat",
        help="Start an interactive Q&A session against the ingested documents.",
    )
    p_chat.set_defaults(func=cmd_chat)

    return parser


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


def _die(message: str) -> None:
    """Print an error message and exit with a non-zero status."""
    print(f"\n[Error] {message}\n", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
