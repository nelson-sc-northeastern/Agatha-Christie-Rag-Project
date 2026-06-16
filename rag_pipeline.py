"""
rag_pipeline.py
---------------
Connects the vector store and Mistral to answer questions about Christie's books.

Usage:
    from rag_pipeline import ChristiePipeline

    pipeline = ChristiePipeline()
    pipeline.setup()   # first run: fetches, chunks, embeds (~5 min)
                       # subsequent runs: loads from disk  (~5 sec)

    # Blocking answer
    answer = pipeline.ask("How does Poirot use his little grey cells?")
    print(answer.text)
    print(answer.sources)

    # Streaming answer (for UI)
    for token in pipeline.stream("What is the relationship between Poirot and Hastings?"):
        print(token, end='', flush=True)
"""

import time
from dataclasses import dataclass, field

import ollama

from gutenberg_fetcher import fetch_batch, christie_novels, christie_all
from chunker          import chunk_books, chunk_stats
from vector_store     import (
    ChristieVectorStore, build_store, load_store,
    store_exists, SearchResult,
)
from local_llm import (
    DEFAULT_MODEL, GENERATION_CONFIG,
    check_ollama,
)


# ── Config ─────────────────────────────────────────────────────────────────────

# How many chunks to retrieve per query.
# 5 is a good balance: enough context without bloating the prompt.
DEFAULT_K = 5

# Prompt sent to Mistral for every query.
# Strict grounding: the model must cite and must not go beyond the passages.
SYSTEM_PROMPT = """You are a literary assistant specialising in Agatha Christie's detective fiction.
Answer questions using ONLY the passages provided. For every claim you make, cite the source
as (Book Title, Chapter). If the passages do not contain enough information to answer,
say so clearly — do not guess or draw on outside knowledge."""

QUERY_PROMPT_TEMPLATE = """{system}

--- Passages ---
{context}
--- End of passages ---

Question: {question}

Answer (cite sources inline):"""


# ── Answer dataclass ───────────────────────────────────────────────────────────

@dataclass
class Answer:
    question:     str
    text:         str
    sources:      list[SearchResult]
    model:        str
    retrieval_ms: int   # time spent on vector search
    generation_ms: int  # time spent on LLM generation

    @property
    def cited_sources(self) -> list[str]:
        """Deduplicated list of 'Book — Chapter' strings used as context."""
        seen, result = set(), []
        for s in self.sources:
            key = s.citation()
            if key not in seen:
                seen.add(key)
                result.append(key)
        return result

    def __repr__(self):
        return (
            f"Answer(\n"
            f"  question={self.question!r},\n"
            f"  model={self.model!r},\n"
            f"  retrieval={self.retrieval_ms}ms, "
            f"generation={self.generation_ms}ms,\n"
            f"  sources={self.cited_sources}\n"
            f")"
        )


# ── Pipeline ───────────────────────────────────────────────────────────────────

class ChristiePipeline:
    """
    End-to-end RAG pipeline for Agatha Christie's novels.

    Lifecycle:
        pipeline = ChristiePipeline()
        pipeline.setup()                  # once — builds or loads store
        answer   = pipeline.ask("...")    # blocking
        for tok in pipeline.stream("..."): ...   # streaming

    Optional at init:
        model       — Ollama model name  (default: "mistral")
        k           — chunks to retrieve (default: 5)
        corpus      — "novels" (default) | "all" (includes short stories)
    """

    def __init__(
        self,
        model:  str = DEFAULT_MODEL,
        k:      int = DEFAULT_K,
        corpus: str = "novels",   # "novels" | "all"
    ):
        self.model  = model
        self.k      = k
        self.corpus = corpus
        self._store: ChristieVectorStore | None = None

    # ── Setup ──────────────────────────────────────────────────────────────────

    def setup(self, force_rebuild: bool = False) -> None:
        """
        Prepare the pipeline. Idempotent — safe to call on every startup.

        First call  (~5 min): fetches books, chunks them, embeds, persists.
        Later calls (~5 sec): loads existing store from disk.

        Args:
            force_rebuild: wipe the store and rebuild from scratch.
        """
        print("── Christie RAG Pipeline ──────────────────────────────")

        # 1. Check Ollama is running
        if not check_ollama():
            raise RuntimeError(
                "Ollama is not running or the model is not available.\n"
                "Start Ollama and run: ollama pull mistral"
            )

        # 2. Build or load the vector store
        if store_exists() and not force_rebuild:
            print("\nLoading vector store from disk ...")
            self._store = load_store()
        else:
            if force_rebuild:
                print("\nForce rebuild requested — re-embedding all books ...")
            else:
                print("\nNo store found — building from scratch ...")

            keys  = christie_novels() if self.corpus == "novels" else christie_all()
            print(f"\nFetching {len(keys)} books from Project Gutenberg ...")
            books = fetch_batch(keys)

            print(f"\nChunking {len(books)} books ...")
            chunks = chunk_books(books)
            stats  = chunk_stats(chunks)
            print(f"  {stats['total_chunks']} chunks, "
                  f"avg {stats['avg_tokens']} tokens each")

            print(f"\nEmbedding and indexing ...")
            self._store = build_store(
                chunks,
                overwrite=force_rebuild,
            )

        stats = self._store.stats()
        print(f"\nReady — {stats['total_chunks']} chunks across "
              f"{stats['books_indexed']} books.")
        print("──────────────────────────────────────────────────────\n")

    # ── Query ──────────────────────────────────────────────────────────────────

    def ask(
        self,
        question:      str,
        k:             int | None = None,
        book_filter:   str | None = None,
        series_filter: str | None = None,
        year_from:     int | None = None,
        year_to:       int | None = None,
    ) -> Answer:
        """
        Ask a question and return a full Answer object.

        Args:
            question:      natural-language question about Christie's work
            k:             override default number of chunks to retrieve
            book_filter:   restrict retrieval to one book (exact title)
            series_filter: restrict to "poirot", "tommy", "standalone", or "quin"
            year_from:     restrict to books from this year onwards
            year_to:       restrict to books up to this year

        Returns:
            Answer with .text, .sources, and timing info.

        Usage:
            answer = pipeline.ask("How does Poirot's method differ from other detectives?")
            answer = pipeline.ask("poison", book_filter="The Mysterious Affair at Styles")
            answer = pipeline.ask("disguise", series_filter="poirot", k=6)
        """
        self._require_setup()
        k = k or self.k

        # Retrieve
        t0 = time.monotonic()
        sources = self._store.search(
            question,
            k=k,
            book_filter=book_filter,
            series_filter=series_filter,
            year_from=year_from,
            year_to=year_to,
        )
        retrieval_ms = int((time.monotonic() - t0) * 1000)

        # Build prompt
        context = "\n\n".join(r.as_context_block() for r in sources)
        prompt  = QUERY_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            context=context,
            question=question,
        )

        # Generate
        t1 = time.monotonic()
        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options=GENERATION_CONFIG,
        )
        generation_ms = int((time.monotonic() - t1) * 1000)
        answer_text   = response["message"]["content"].strip()

        return Answer(
            question=question,
            text=answer_text,
            sources=sources,
            model=self.model,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )

    def stream(
        self,
        question:      str,
        k:             int | None = None,
        book_filter:   str | None = None,
        series_filter: str | None = None,
        year_from:     int | None = None,
        year_to:       int | None = None,
    ):
        """
        Stream the answer token by token. Yields strings.
        Also yields the retrieved sources as the final item (a list[SearchResult]).

        Usage:
            for item in pipeline.stream("Who killed Roger Ackroyd?"):
                if isinstance(item, list):
                    sources = item   # final item is always the source list
                else:
                    print(item, end='', flush=True)   # token
        """
        self._require_setup()
        k = k or self.k

        sources = self._store.search(
            question,
            k=k,
            book_filter=book_filter,
            series_filter=series_filter,
            year_from=year_from,
            year_to=year_to,
        )

        context = "\n\n".join(r.as_context_block() for r in sources)
        prompt  = QUERY_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            context=context,
            question=question,
        )

        for chunk in ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options=GENERATION_CONFIG,
            stream=True,
        ):
            yield chunk["message"]["content"]

        # Yield sources last so the caller can display citations
        yield sources

    # ── Info ───────────────────────────────────────────────────────────────────

    def books(self) -> list[str]:
        """List of book titles currently indexed."""
        self._require_setup()
        return self._store.books()

    def stats(self) -> dict:
        """Store statistics."""
        self._require_setup()
        return self._store.stats()

    def is_ready(self) -> bool:
        return self._store is not None

    # ── Internal ───────────────────────────────────────────────────────────────

    def _require_setup(self) -> None:
        if self._store is None:
            raise RuntimeError("Pipeline not set up. Call pipeline.setup() first.")


# ── CLI demo ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline = ChristiePipeline()
    pipeline.setup()

    questions = [
        "How does Poirot use his little grey cells to solve crimes?",
        "What is the relationship between Poirot and Hastings?",
        "How does Christie use red herrings to mislead the reader?",
    ]

    for question in questions:
        print(f"\nQ: {question}")
        print("─" * 60)

        answer = pipeline.ask(question)
        print(answer.text)

        print(f"\nSources ({answer.retrieval_ms}ms retrieval, "
              f"{answer.generation_ms}ms generation):")
        for src in answer.cited_sources:
            print(f"  • {src}")
        print()
