"""
rag.py – Retrieval-Augmented Generation chain.

Retrieves the most relevant chunks from the Chroma store, feeds them to
gpt-4o-mini as context, and returns the answer plus the source file paths.

Uses a plain LCEL pipeline (langchain_core) — compatible with LangChain 1.x
which removed the legacy langchain.chains module.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from .ingest import load_vectorstore

# ------------------------------------------------------------------
# Prompt
# ------------------------------------------------------------------
_SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions strictly based on the \
provided document excerpts.

Rules you MUST follow:
1. Answer only from the information in the excerpts below.
2. If the answer is not contained in the excerpts, reply with exactly:
   "I don't know."
3. Cite nothing outside the provided context.
4. Be concise and accurate.

Context excerpts:
{context}
"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)

# ------------------------------------------------------------------
# Types
# ------------------------------------------------------------------

class ChatResult(TypedDict):
    answer: str
    sources: list[str]   # deduplicated list of source file paths


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _format_docs(docs: list) -> str:
    """Concatenate document page_content into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

class DocChat:
    """
    RAG wrapper using a plain LCEL pipeline.  Create once, call ask() many times.

    Parameters
    ----------
    model:
        OpenAI chat model name.  Defaults to gpt-4o-mini.
    k:
        Number of chunks to retrieve per query.
    """

    def __init__(self, model: str = "gpt-4o-mini", k: int = 4) -> None:
        vectorstore = load_vectorstore()   # raises clearly if store is missing

        self._retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

        llm = ChatOpenAI(model=model, temperature=0)

        # LCEL pipeline:
        #   1. Retrieve docs and pass the question through in parallel
        #   2. Format docs into a context string
        #   3. Fill the prompt template
        #   4. Call the LLM
        #   5. Parse the string output
        self._chain = (
            RunnablePassthrough.assign(
                context=lambda x: _format_docs(self._retriever.invoke(x["question"]))
            )
            | _PROMPT
            | llm
            | StrOutputParser()
        )

    def ask(self, question: str) -> ChatResult:
        """
        Ask a question and return the answer with source file paths.

        Parameters
        ----------
        question:
            Natural-language question from the user.

        Returns
        -------
        ChatResult
            answer  – the model's response (or "I don't know.").
            sources – deduplicated list of source file paths.
        """
        if not question.strip():
            return ChatResult(answer="Please enter a question.", sources=[])

        # Retrieve docs separately so we can surface their source metadata
        docs = self._retriever.invoke(question)

        answer: str = self._chain.invoke({"question": question})

        # Deduplicate source paths
        sources: list[str] = []
        seen: set[str] = set()
        for doc in docs:
            raw = doc.metadata.get("source", "")
            if raw and raw not in seen:
                try:
                    display = str(Path(raw).resolve().relative_to(Path.cwd()))
                except ValueError:
                    display = raw
                sources.append(display)
                seen.add(raw)

        return ChatResult(answer=answer, sources=sources)
