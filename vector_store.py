"""
vector_store.py
---------------
Embeds chunks created by Chunker and manages the ChromaDB vector store for the Christie RAG project.

Embeddings are generated locally using sentence-transformers (no API key needed).
The store persists to disk so books only need to be embedded once.
Store should be withing project file use DB_PATH to adjust

Install dependencies:
    pip install chromadb sentence-transformers

Usage:
    # First run — build the store from scratch
    from gutenberg_fetcher import fetch_batch, christie_novels
    from chunker import chunk_books
    from vector_store import build_store, load_store

    books  = fetch_batch(christie_novels())
    chunks = chunk_books(books)
    store  = build_store(chunks)

    # Subsequent runs — load from disk (fast)
    store = load_store()

    # Query
    results = store.search("How does Poirot use his little grey cells?", k=5)
    for r in results:
        print(r)
"""

import os
import time
import chromadb
from chromadb.utils import embedding_functions
from dataclasses import dataclass
from chunker import Chunk


# ── Config ─────────────────────────────────────────────────────────────────────
# Persist the database here so embeddings survive between sessions.
# Change this path if you want the store somewhere else.
DB_PATH = r"C:\Users\Scott\chroma_db"

# Collection name inside ChromaDB
COLLECTION_NAME = "christie_books"

# Local embedding model
# all-MiniLM-L6-v2: deafult embedding model
# can use alternatives if prefered
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# How many chunks to embed in one batch.
# 64 fits comfortably in your VRAM alongside the embedding model.
# change as needed if your system has 16gb of vram 64 is good.
EMBED_BATCH_SIZE = 64


# ── Result dataclass ───────────────────────────────────────────────────────────
@dataclass
class SearchResult:
    text:          str
    score:         float    # cosine similarity (0–1, higher = more similar)
    book_title:    str
    author:        str
    series:        str
    year:          int
    chapter_title: str
    chapter_index: int
    chunk_index:   int
    chunk_id:      str

    def __repr__(self):
        return (
            f"SearchResult(score={self.score:.3f}, "
            f"book={self.book_title!r}, "
            f"chapter={self.chapter_title!r})"
        )

    def citation(self) -> str:
        """Human-readable source citation for the RAG prompt."""
        return f"{self.book_title} — {self.chapter_title}"

    def as_context_block(self) -> str:
        """
        Formatted passage ready to be injected into the RAG prompt.
        Includes a citation header so the LLM knows where each passage is from.
        """
        return f"[{self.citation()}]\n{self.text}"


# ── Store class ────────────────────────────────────────────────────────────────
class ChristieVectorStore:
    """
    Wraps ChromaDB with convenience methods for the Christie RAG pipeline.

    Don't instantiate directly — use build_store() or load_store().
    """

    def __init__(self, collection: chromadb.Collection):
        self._collection = collection

    # ── Querying ───────────────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        k: int = 5,
        book_filter: str | None = None,
        series_filter: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[SearchResult]:
        """
        Semantic search over all embedded chunks.

        Args:
            query:         natural-language question or phrase
            k:             number of results to return
            book_filter:   restrict to a specific book title (exact match)
            series_filter: restrict to a series — "poirot", "tommy", "standalone", "quin"
            year_from:     restrict to books published from this year onwards
            year_to:       restrict to books published up to this year

        Returns:
            List of SearchResult ordered by relevance (highest score first).

        Usage:
            results = store.search("Poirot grey cells method", k=5)
            results = store.search("murder weapon", k=4, book_filter="Dracula")
            results = store.search("disguise", series_filter="poirot", k=6)
        """
        where = _build_where_filter(book_filter, series_filter, year_from, year_to)

        kwargs = dict(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results = []
        docs      = raw["documents"][0]
        metas     = raw["metadatas"][0]
        distances = raw["distances"][0]

        for doc, meta, dist in zip(docs, metas, distances):
            results.append(SearchResult(
                text          = doc,
                score         = _distance_to_score(dist),
                book_title    = meta.get("title", ""),
                author        = meta.get("author", ""),
                series        = meta.get("series", ""),
                year          = meta.get("year", 0),
                chapter_title = meta.get("chapter_title", ""),
                chapter_index = meta.get("chapter_index", 0),
                chunk_index   = meta.get("chunk_index", 0),
                chunk_id      = meta.get("chunk_id", ""),
            ))

        return results

    def search_as_context(
        self,
        query: str,
        k: int = 5,
        **filter_kwargs,
    ) -> str:
        """
        Convenience wrapper that returns a single formatted context string
        ready to be injected directly into the RAG prompt.

        Usage:
            context = store.search_as_context("Poirot's method", k=5)
            # then pass context to local_llm.ask(question, context=context)
        """
        results = self.search(query, k=k, **filter_kwargs)
        return "\n\n".join(r.as_context_block() for r in results)

    # ── Inspection ────────────────────────────────────────────────────────────
    def count(self) -> int:
        """Total number of chunks in the store."""
        return self._collection.count()

    def books(self) -> list[str]:
        """Alphabetical list of book titles in the store."""
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted(set(m["title"] for m in all_meta))

    def stats(self) -> dict:
        """Summary statistics about the store contents."""
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        if not all_meta:
            return {}
        titles  = [m["title"]  for m in all_meta]
        series  = [m["series"] for m in all_meta]
        return {
            "total_chunks":  len(all_meta),
            "books_indexed": len(set(titles)),
            "book_titles":   sorted(set(titles)),
            "series_counts": {s: series.count(s) for s in set(series)},
        }


# ── Build and load ─────────────────────────────────────────────────────────────
def build_store(
    chunks: list[Chunk],
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    embedding_model: str = EMBEDDING_MODEL,
    batch_size: int = EMBED_BATCH_SIZE,
    overwrite: bool = False,
) -> ChristieVectorStore:
    """
    Embed all chunks and persist them to ChromaDB.

    This only needs to run once. Subsequent calls can use load_store() which
    skips embedding and loads straight from disk.

    Args:
        chunks:           list of Chunk objects from chunker.chunk_books()
        db_path:          directory to persist ChromaDB data
        collection_name:  ChromaDB collection name
        embedding_model:  sentence-transformers model name
        batch_size:       chunks per embedding batch
        overwrite:        if True, delete and rebuild existing collection

    Returns:
        ChristieVectorStore ready to query.

    Usage:
        store = build_store(chunks)
        store = build_store(chunks, overwrite=True)   # rebuild from scratch
    """
    if not chunks:
        raise ValueError("chunks list is empty — fetch and chunk books first.")

    client     = _get_client(db_path)
    embed_fn   = _get_embedding_function(embedding_model)

    if overwrite:
        try:
            client.delete_collection(collection_name)
            print(f"Deleted existing collection '{collection_name}'.")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Skip chunks already in the store (safe to re-run)
    existing_ids = set(collection.get(include=[])["ids"])
    new_chunks   = [c for c in chunks if c.chunk_id not in existing_ids]

    if not new_chunks:
        print(f"All {len(chunks)} chunks already indexed. Nothing to do.")
        return ChristieVectorStore(collection)

    print(f"Embedding {len(new_chunks)} chunks ({len(existing_ids)} already indexed) ...")
    print(f"Model: {embedding_model}  |  Batch size: {batch_size}")
    print(f"Persisting to: {os.path.abspath(db_path)}\n")

    total_batches = (len(new_chunks) + batch_size - 1) // batch_size

    for batch_num, i in enumerate(range(0, len(new_chunks), batch_size), start=1):
        batch = new_chunks[i : i + batch_size]
        t0 = time.time()

        collection.add(
            ids        = [c.chunk_id for c in batch],
            documents  = [c.text     for c in batch],
            metadatas  = [c.to_metadata() for c in batch],
        )

        elapsed = time.time() - t0
        done    = min(i + batch_size, len(new_chunks))
        print(f"  Batch {batch_num}/{total_batches} "
              f"({done}/{len(new_chunks)} chunks) "
              f"— {elapsed:.1f}s")

    print(f"\nDone. {collection.count()} chunks indexed in '{collection_name}'.")
    return ChristieVectorStore(collection)

# if store already built just fetch or fetch from just built store
def load_store(
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    embedding_model: str = EMBEDDING_MODEL,
) -> ChristieVectorStore:
    """
    Load an existing ChromaDB store from disk.

    Raises RuntimeError if the store doesn't exist yet
    (run build_store() first).

    Usage:
        store = load_store()
        results = store.search("Poirot and Hastings")
    """
    if not os.path.exists(db_path):
        raise RuntimeError(
            f"No database found at '{db_path}'.\n"
            f"Run build_store(chunks) first to embed and persist your chunks."
        )

    client     = _get_client(db_path)
    embed_fn   = _get_embedding_function(embedding_model)

    try:
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embed_fn,
        )
    except Exception:
        raise RuntimeError(
            f"Collection '{collection_name}' not found in '{db_path}'.\n"
            f"Run build_store(chunks) to create it."
        )

    count = collection.count()
    print(f"Loaded '{collection_name}' — {count} chunks indexed.")
    return ChristieVectorStore(collection)

# check if local store exists using DB_PATH
def store_exists(
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
) -> bool:
    """
    Return True if a persisted store already exists.
    Use this to decide whether to call build_store() or load_store().

    Usage:
        if store_exists():
            store = load_store()
        else:
            chunks = chunk_books(fetch_batch(christie_novels()))
            store  = build_store(chunks)
    """
    if not os.path.exists(db_path):
        return False
    try:
        client = _get_client(db_path)
        collection = client.get_collection(collection_name)
        return collection.count() > 0
    except Exception:
        return False


# ── Internal helpers ───────────────────────────────────────────────────────────
def _get_client(db_path: str) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=db_path)


def _get_embedding_function(model_name: str):
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        device="cuda",   # uses your RTX 4080 Super automatically
    )


def _distance_to_score(distance: float) -> float:
    """
    Convert ChromaDB's cosine distance (0=identical, 2=opposite)
    to a similarity score (1=identical, 0=unrelated).
    """
    return round(1.0 - (distance / 2.0), 4)


def _build_where_filter(
    book_filter:   str | None,
    series_filter: str | None,
    year_from:     int | None,
    year_to:       int | None,
) -> dict | None:
    """
    Build a ChromaDB $and/$eq/$gte/$lte where-clause from optional filters.
    Returns None if no filters are set (avoids passing empty where= to Chroma).
    """
    conditions = []

    if book_filter:
        conditions.append({"title": {"$eq": book_filter}})
    if series_filter:
        conditions.append({"series": {"$eq": series_filter}})
    if year_from is not None:
        conditions.append({"year": {"$gte": year_from}})
    if year_to is not None:
        conditions.append({"year": {"$lte": year_to}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


# ── CLI demo ───────────────────────────────────────────────────────────────────
# for testing vector store is creating local chromaDB
if __name__ == "__main__":
    from gutenberg_fetcher import fetch_batch, christie_novels
    from chunker import chunk_books

    # Build or load
    if store_exists():
        print("Store already exists — loading from disk.\n")
        store = load_store()
    else:
        print("Building store from scratch ...\n")
        books  = fetch_batch(christie_novels())
        chunks = chunk_books(books)
        store  = build_store(chunks)

    # Stats
    print()
    stats = store.stats()
    print(f"Total chunks : {stats['total_chunks']}")
    print(f"Books indexed: {stats['books_indexed']}")
    for title in stats["book_titles"]:
        print(f"  • {title}")

    # Queries
    queries = [
        "How does Poirot use his little grey cells to solve crimes?",
        "What is the relationship between Poirot and Hastings?",
        "Describe a scene involving a mysterious letter or document.",
    ]

    print()
    for q in queries:
        print(f"\nQuery: {q!r}")
        print("-" * 60)
        results = store.search(q, k=3)
        for r in results:
            print(f"  [{r.score:.3f}] {r.citation()}")
            print(f"         {r.text[:120].strip()} ...")
