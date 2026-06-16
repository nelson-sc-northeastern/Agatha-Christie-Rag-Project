"""
chunker.py
----------
Splits loaded book stored as Book objects into overlapping token-sized chunks based on parameters 
CHUNK_SIZE and overlap is controlled by CHUNK_OVERLAP.


Each chunks carries entire metadata so vector store and LLM can correctly cite where a passage came from.

TOKENIZER_MODEL is "cl100k_base" as local llm used is Mistral

Install dependencies:
    pip install tiktoken

Usage:
    from gutenberg_fetcher import fetch
    from chunker import chunk_book, chunk_books

    book   = fetch("murder_of_roger_ackroyd")
    chunks = chunk_book(book)

    # or for multiple books:
    from gutenberg_fetcher import fetch_batch, christie_novels
    books  = fetch_batch(christie_novels())
    chunks = chunk_books(books)
"""

import re
import tiktoken
from dataclasses import dataclass, field
from gutenberg_fetcher import Book, Chapter # pull already created classes for use across files


# ── Config ─────────────────────────────────────────────────────────────────────
# cl100k_base is the tokenizer used by OpenAI embeddings and Mistral-family models.
# Keeping it consistent between chunking and embedding avoids token-count drift.
TOKENIZER_MODEL = "cl100k_base"

CHUNK_SIZE    = 400   # target tokens per chunk — fits comfortably in context
CHUNK_OVERLAP = 75    # tokens of overlap between adjacent chunks
                      # overlap preserves sentence continuity across boundaries
                      # overlap is required in case answer to required question
                      # is split between chunks so 75 overlap between  
                      # following chunk ensures we can 
                      # check few sentences after a chunk
MIN_CHUNK_TOKENS = 30 # discard chunks shorter than this (likely stray headings)


# ── Data model ─────────────────────────────────────────────────────────────────
@dataclass
class Chunk:
    # Content
    text: str
    token_count: int

    # Source metadata — attached to every chunk so the LLM can cite it
    chunk_id: str          # unique: "{gutenberg_id}-{chapter_idx}-{chunk_idx}"
    book_title: str
    author: str
    series: str
    year: int
    chapter_title: str
    chapter_index: int
    chunk_index: int       # position within its chapter (0-based)

    def __repr__(self):
        return (
            f"Chunk(id={self.chunk_id!r}, "
            f"book={self.book_title!r}, "
            f"chapter={self.chapter_title!r}, "
            f"tokens={self.token_count})"
        )

    def to_metadata(self) -> dict:
        """
        Returns the metadata dict in the format LangChain / ChromaDB expects.
        The 'text' field is stored separately as the document's page_content.
        """
        return {
            "chunk_id":      self.chunk_id,
            "title":         self.book_title,
            "author":        self.author,
            "series":        self.series,
            "year":          self.year,
            "chapter_title": self.chapter_title,
            "chapter_index": self.chapter_index,
            "chunk_index":   self.chunk_index,
            "token_count":   self.token_count,
        }


# ── Tokenizer ──────────────────────────────────────────────────────────────────
# tiktoken is preferred (exact BPE counts), but falls back to a fast word-based
# estimator if its BPE data file cannot be fetched (offline / restricted envs).

_tokenizer_cache = None
_use_tiktoken = None  # resolved once on first call


def _get_tokenizer():
    """Return the tiktoken encoder, or None if unavailable."""
    global _tokenizer_cache, _use_tiktoken
    if _use_tiktoken is None:
        try:
            # try to pulls tiktoken if available
            _tokenizer_cache = tiktoken.get_encoding(TOKENIZER_MODEL)
            _use_tiktoken = True
        except Exception:
            _use_tiktoken = False
    return _tokenizer_cache if _use_tiktoken else None


def _tokenize(text: str) -> list:
    """
    Tokenize text. Uses tiktoken BPE when available, otherwise whitespace-splits
    (approx 1 token per word for English prose — accurate enough for chunking).
    """
    enc = _get_tokenizer()
    if enc is not None:
        return enc.encode(text)
    return text.split()


def count_tokens(text: str) -> int:
    """Return the number of tokens in a string."""
    return len(_tokenize(text))


# ── Text cleaning ──────────────────────────────────────────────────────────────
def _clean_chapter_text(text: str) -> str:
    """
    Light cleaning applied before chunking:
      - Collapse runs of blank lines into a single blank line
      - Strip leading/trailing whitespace from each line
      - Remove lines that are just underscores or dashes (formatting artifacts)
      - Normalise Windows line endings
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove pure-decoration lines
    text = re.sub(r"^\s*[_\-=*]{3,}\s*$", "", text, flags=re.MULTILINE)
    # Normalise whitespace within lines (preserve paragraph breaks)
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    # Collapse 3+ consecutive blank lines → 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Sentence-aware splitting ───────────────────────────────────────────────────
def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences while keeping the delimiter attached to each
    sentence (e.g. "Hello." not "Hello" + ".").

    Handles:
      - Standard punctuation: . ! ?
      - Ellipsis: ...
      - Quoted speech endings: ." !' ?'
      - Paragraph breaks (treated as implicit sentence boundaries)
    """
    # First split on paragraph breaks
    paragraphs = re.split(r"\n\n+", text)
    sentences = []
    sentence_end = re.compile(r'(?<=[.!?])["\']?\s+(?=[A-Z"\'])')

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        #Split on sentence boundaries within the paragraph
        parts = sentence_end.split(para)
        sentences.extend(p.strip() for p in parts if p.strip())

    return sentences


# ── Core chunking logic ────────────────────────────────────────────────────────
def _split_oversized_sentence(text: str, chunk_size: int) -> list[str]:
    """
    Split a single sentence that exceeds chunk_size into word-boundary segments.
    Used as a last resort — sentence integrity is preferred when possible.
    """
    words = text.split()
    segments, current = [], []
    current_len = 0
    for word in words:
        word_len = len(_tokenize(word))
        if current and current_len + word_len > chunk_size:
            segments.append(" ".join(current))
            current, current_len = [], 0
        current.append(word)
        current_len += word_len
    if current:
        segments.append(" ".join(current))
    return segments


def _flush_chunk(
    window_sents: list[str],
    window_tokenized: list[list],
    book: Book,
    chapter: Chapter,
    chunk_idx: int,
) -> Chunk:
    """Build a Chunk from the current window."""
    return Chunk(
        text          = " ".join(window_sents),
        token_count   = sum(len(t) for t in window_tokenized),
        chunk_id      = f"{book.gutenberg_id}-{chapter.index}-{chunk_idx}",
        book_title    = book.title,
        author        = book.author,
        series        = book.series,
        year          = book.year,
        chapter_title = chapter.title,
        chapter_index = chapter.index,
        chunk_index   = chunk_idx,
    )


def _build_overlap(
    window_sents: list[str],
    window_tokenized: list[list],
    overlap: int,
) -> tuple[list[str], list[list]]:
    """
    Return the tail of the window that fits within the overlap token budget.

    Iterates from the END of the window backwards, accumulating sentences
    until the overlap budget is spent. Uses window_tokenized directly so
    token counts are always correct regardless of where in the chapter
    the window sits.
    """
    kept_sents, kept_tok = [], []
    budget = 0
    for s, t in zip(reversed(window_sents), reversed(window_tokenized)):
        if budget + len(t) > overlap:
            break
        kept_sents.insert(0, s)
        kept_tok.insert(0, t)
        budget += len(t)
    return kept_sents, kept_tok


def _chunk_chapter(
    chapter: Chapter,
    book: Book,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    """
    Split a single chapter into overlapping token-sized chunks.

    Strategy:
      1. Clean the text and split into sentences.
      2. Any sentence longer than chunk_size is itself split on word boundaries.
      3. Greedily fill a window up to chunk_size tokens.
      4. On overflow: flush the window as a chunk, then slide forward keeping
         the last `overlap` tokens as the start of the next window.
         The overlap is computed from window_tokenized (the token lists of the
         actual window sentences) — not from the global sentence list — so it
         stays accurate across all flushes.
      5. Discard chunks below MIN_CHUNK_TOKENS.
    """
    cleaned = _clean_chapter_text(chapter.text)
    raw_sentences = _split_sentences(cleaned)

    if not raw_sentences:
        return []

    # Expand any sentence that is itself longer than chunk_size
    sentences: list[str] = []
    for s in raw_sentences:
        toks = _tokenize(s)
        if len(toks) > chunk_size:
            sentences.extend(_split_oversized_sentence(s, chunk_size))
        else:
            sentences.append(s)

    # Pre-tokenize every (possibly expanded) sentence once
    tokenized: list[list] = [_tokenize(s) for s in sentences]

    chunks: list[Chunk] = []
    window_sents:     list[str]  = []
    window_tokenized: list[list] = []   # parallel to window_sents; never stale
    chunk_idx = 0

    for sent_text, sent_toks in zip(sentences, tokenized):
        window_size = sum(len(t) for t in window_tokenized)

        # Flush if adding this sentence would overflow the window
        if window_sents and window_size + len(sent_toks) > chunk_size:
            if window_size >= MIN_CHUNK_TOKENS:
                chunks.append(_flush_chunk(
                    window_sents, window_tokenized, book, chapter, chunk_idx
                ))
                chunk_idx += 1

            # Slide: keep tail of window within overlap budget
            window_sents, window_tokenized = _build_overlap(
                window_sents, window_tokenized, overlap
            )

        window_sents.append(sent_text)
        window_tokenized.append(sent_toks)

    # Flush remaining content
    if window_sents:
        final_size = sum(len(t) for t in window_tokenized)
        if final_size >= MIN_CHUNK_TOKENS:
            chunks.append(_flush_chunk(
                window_sents, window_tokenized, book, chapter, chunk_idx
            ))

    return chunks


# ── Public API ─────────────────────────────────────────────────────────────────
def chunk_book(
    book: Book,
    chunk_size: int  = CHUNK_SIZE,
    overlap: int     = CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Chunk all chapters of a single book.

    Args:
        book:       a Book object from gutenberg_fetcher
        chunk_size: target tokens per chunk
        overlap:    token overlap between adjacent chunks

    Returns:
        List of Chunk objects ordered by (chapter, position).

    Usage:
        book   = fetch("dracula")
        chunks = chunk_book(book)
        print(f"{len(chunks)} chunks from {book.title}")
    """
    all_chunks: list[Chunk] = []

    for chapter in book.chapters:
        chapter_chunks = _chunk_chapter(chapter, book, chunk_size, overlap)
        all_chunks.extend(chapter_chunks)

    return all_chunks


def chunk_books(
    books: list[Book],
    chunk_size: int = CHUNK_SIZE,
    overlap: int    = CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Chunk a list of books into a single flat list of chunks.

    Usage:
        books  = fetch_batch(christie_novels())
        chunks = chunk_books(books)
        print(f"{len(chunks)} total chunks across {len(books)} books")
    """
    all_chunks: list[Chunk] = []
    for book in books:
        book_chunks = chunk_book(book, chunk_size, overlap)
        print(f"  {book.title:<45} → {len(book_chunks):>4} chunks")
        all_chunks.extend(book_chunks)
    return all_chunks


def chunk_stats(chunks: list[Chunk]) -> dict:
    """
    Return a summary dict useful for debugging and README writeups.

    Usage:
        stats = chunk_stats(chunks)
        print(stats)
    """
    if not chunks:
        return {}

    token_counts  = [c.token_count for c in chunks]
    books_covered = set(c.book_title for c in chunks)

    return {
        "total_chunks":    len(chunks),
        "books_covered":   len(books_covered),
        "book_titles":     sorted(books_covered),
        "avg_tokens":      round(sum(token_counts) / len(token_counts), 1),
        "min_tokens":      min(token_counts),
        "max_tokens":      max(token_counts),
        "total_tokens":    sum(token_counts),
    }


# ── CLI demo ───────────────────────────────────────────────────────────────────
# for testing
if __name__ == "__main__":
    from gutenberg_fetcher import fetch_batch, christie_novels

    print("Fetching Christie novels ...\n")
    books = fetch_batch(christie_novels())

    print("\nChunking ...\n")
    chunks = chunk_books(books)

    print("\n── Stats ───────────────────────────────────────")
    stats = chunk_stats(chunks)
    for k, v in stats.items():
        if k != "book_titles":
            print(f"  {k:<20} {v}")
    print("\nBooks covered:")
    for title in stats["book_titles"]:
        print(f"  • {title}")

    print("\n── Sample chunks ────────────────────────────────")
    for chunk in chunks[:3]:
        print(f"\n{chunk}")
        print(f"  Text preview: {chunk.text[:180].strip()!r}")
