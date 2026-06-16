"""
gutenberg_fetcher.py
--------------------
Fetches and parses Agatha Christie books from Project Gutenberg.

All 14 Christie titles currently available on Gutenberg are included using two configs.
1: christie_novels() returns the 12 full-length novels.
2: christie_all()    returns all 14 titles (novels + short story collections).

By default only the full length novels on gutenberg are implemented

Install dependencies:
    pip install requests
"""

import re
import requests
from dataclasses import dataclass, field


# ── Catalogue ──────────────────────────────────────────────────────────────────
# All Agatha Christie titles on Project Gutenberg as of 2026.
# IDs verified at https://www.gutenberg.org/ebooks/author/451
#
# Series key: categorize novels based on series/detective(s)
#   poirot  — Hercule Poirot
#   tommy   — Tommy & Tuppence
#   quin    — Mr. Quin / Mr. Satterthwaite
#   standalone

#manual catalogue to categorize novels based or series key
CATALOGUE = {
    # ── Poirot novels ──────────────────────────────────────────────────────────
    "mysterious_affair_at_styles": {
        "id": 863,
        "title": "The Mysterious Affair at Styles",
        "series": "poirot",
        "year": 1920,
        "notes": "First Poirot novel",
    },
    "murder_on_the_links": {
        "id": 58866,
        "title": "The Murder on the Links",
        "series": "poirot",
        "year": 1923,
    },
    "murder_of_roger_ackroyd": {
        "id": 69087,
        "title": "The Murder of Roger Ackroyd",
        "series": "poirot",
        "year": 1926,
        "notes": "Considered one of the greatest mystery novels ever written",
    },
    "big_four": {
        "id": 70114,
        "title": "The Big Four",
        "series": "poirot",
        "year": 1927,
    },
    "mystery_of_blue_train": {
        "id": 72824,
        "title": "The Mystery of the Blue Train",
        "series": "poirot",
        "year": 1928,
    },

    # ── Tommy & Tuppence novels ────────────────────────────────────────────────
    "secret_adversary": {
        "id": 1155,
        "title": "The Secret Adversary",
        "series": "tommy",
        "year": 1922,
        "notes": "First Tommy & Tuppence novel",
    },

    # ── Standalone novels ──────────────────────────────────────────────────────
    "man_in_the_brown_suit": {
        "id": 61168,
        "title": "The Man in the Brown Suit",
        "series": "standalone",
        "year": 1924,
    },
    "secret_of_chimneys": {
        "id": 65238,
        "title": "The Secret of Chimneys",
        "series": "standalone",
        "year": 1925,
    },
    "seven_dials_mystery": {
        "id": 75288,
        "title": "The Seven Dials Mystery",
        "series": "standalone",
        "year": 1929,
    },

    # ── Short story collections ────────────────────────────────────────────────
    "poirot_investigates": {
        "id": 61262,
        "title": "Poirot Investigates",
        "series": "poirot",
        "year": 1924,
        "notes": "Short story collection — 11 cases",
    },
    "mysterious_mr_quin": {
        "id": 78084,
        "title": "The Mysterious Mr. Quin",
        "series": "quin",
        "year": 1930,
        "notes": "Short story collection — 12 stories",
    },

    # ── Individual Poirot short stories (standalone on Gutenberg) ─────────────
    "missing_will": {
        "id": 67173,
        "title": "The Missing Will",
        "series": "poirot",
        "year": 1923,
        "notes": "Short story",
    },
    "plymouth_express_affair": {
        "id": 66446,
        "title": "The Plymouth Express Affair",
        "series": "poirot",
        "year": 1923,
        "notes": "Short story",
    },
    "hunters_lodge_case": {
        "id": 67160,
        "title": "The Hunter's Lodge Case",
        "series": "poirot",
        "year": 1923,
        "notes": "Short story",
    },
}

AUTHOR = "Agatha Christie"

# Gutenberg serves text files from two different path patterns.
# The fetcher tries each in order until one succeeds.
GUTENBERG_URLS = [
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
    "https://www.gutenberg.org/files/{id}/{id}.txt",
]

# Gutenberg blocks the default Python requests User-Agent.
REQUEST_HEADERS = {
    "User-Agent": "AgathaChristieRAG/1.0 (educational project; python-requests)",
}

# tune params for fetching data from gutenberg api.
MAX_RETRIES = 3
RETRY_DELAY = 2   # seconds between retries


# ── Convenience groupings ──────────────────────────────────────────────────────
def christie_novels() -> list[str]:
    """Keys for the 9 full-length novels (excludes all short stories and collections)."""
    excluded = {
        "missing_will",
        "plymouth_express_affair",
        "hunters_lodge_case",
        "poirot_investigates",   # short story collection
        "mysterious_mr_quin",    # short story collection
    }
    return [k for k in CATALOGUE if k not in excluded]


def christie_all() -> list[str]:
    """Keys for every Christie title in the catalogue."""
    return list(CATALOGUE.keys())


def christie_poirot() -> list[str]:
    """Keys for Poirot titles only."""
    return [k for k, v in CATALOGUE.items() if v["series"] == "poirot"]


# ── Data model ─────────────────────────────────────────────────────────────────

@dataclass
class Chapter:
    title: str
    text: str
    index: int  # position in book (0-based)


@dataclass
class Book:
    title: str
    author: str
    gutenberg_id: int
    series: str
    year: int
    chapters: list[Chapter] = field(default_factory=list)
    notes: str = ""

    @property
    def full_text(self) -> str:
        return "\n\n".join(c.text for c in self.chapters)

    @property
    def num_chapters(self) -> int:
        return len(self.chapters)

    @property
    def total_chars(self) -> int:
        return sum(len(c.text) for c in self.chapters)

    def __repr__(self):
        return (
            f"Book(title={self.title!r}, series={self.series!r}, "
            f"year={self.year}, chapters={self.num_chapters}, "
            f"chars={self.total_chars:,})"
        )


# ── Fetch ──────────────────────────────────────────────────────────────────────
def _fetch_text(book_id: int, title: str = "") -> str:
    """
    Download raw text for a Gutenberg book ID.
    Tries each URL in GUTENBERG_URLS in order; retries on transient failures.
    Raises requests.HTTPError if all URLs and retries are exhausted.
    """
    import time as _time
    last_error = None

    for url_template in GUTENBERG_URLS:
        url = url_template.format(id=book_id)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
                response.raise_for_status()
                return response.text
            except requests.HTTPError as e:
                last_error = e
                if e.response is not None and e.response.status_code in (403, 404):
                    break  # no point retrying this URL — try the next one
                if attempt < MAX_RETRIES:
                    _time.sleep(RETRY_DELAY)
            except requests.RequestException as e:
                last_error = e
                if attempt < MAX_RETRIES:
                    _time.sleep(RETRY_DELAY)

    raise requests.HTTPError(
        f"Failed to fetch book {book_id} ({title!r}) "
        f"after trying {len(GUTENBERG_URLS)} URLs: {last_error}"
    )


def fetch(key: str) -> Book:
    """
    Fetch a single Christie book by catalogue key.

    Tries each URL in GUTENBERG_URLS in order, retrying on transient failures.

    Usage:
        book = fetch("murder_of_roger_ackroyd")
        print(book.chapters[0].text[:500])
    """
    if key not in CATALOGUE:
        available = "\n  ".join(CATALOGUE.keys())
        raise ValueError(f"Unknown key {key!r}.\nAvailable keys:\n  {available}")

    entry = CATALOGUE[key]
    print(f"Fetching '{entry['title']}' ({entry['year']}) ...")

    raw_text   = _fetch_text(entry["id"], entry["title"])
    clean_text = _strip_boilerplate(raw_text)
    chapters   = _split_chapters(clean_text)

    book = Book(
        title=entry["title"],
        author=AUTHOR,
        gutenberg_id=entry["id"],
        series=entry["series"],
        year=entry["year"],
        chapters=chapters,
        notes=entry.get("notes", ""),
    )

    print(f"  → {book.num_chapters} chapters, {book.total_chars:,} characters")
    return book


def fetch_batch(keys: list[str], skip_errors: bool = True) -> list[Book]:
    """
    Fetch multiple books by catalogue key.

    Usage:
        books = fetch_batch(christie_novels())
    """
    books = []
    for key in keys:
        try:
            books.append(fetch(key))
        except Exception as e:
            if skip_errors:
                print(f"  [WARN] Skipping {key!r}: {e}")
            else:
                raise
    return books


# ── Text processing ────────────────────────────────────────────────────────────

def _strip_boilerplate(text: str) -> str:
    """Remove the Project Gutenberg legal header and footer."""
    start_markers = [
        "*** START OF THE PROJECT GUTENBERG",
        "*** START OF THIS PROJECT GUTENBERG",
    ]
    end_markers = [
        "*** END OF THE PROJECT GUTENBERG",
        "*** END OF THIS PROJECT GUTENBERG",
        "End of the Project Gutenberg",
        "End of Project Gutenberg",
    ]

    start_idx = 0
    for marker in start_markers:
        idx = text.find(marker)
        if idx != -1:
            start_idx = text.find("\n", idx) + 1
            break

    end_idx = len(text)
    for marker in end_markers:
        idx = text.find(marker)
        if idx != -1:
            end_idx = idx
            break

    return text[start_idx:end_idx].strip()


def _split_chapters(text: str) -> list[Chapter]:
    """
    Split text into chapters. Detects headings like:
      CHAPTER I, Chapter 1, CHAPTER ONE, PART II, etc.

    Falls back to a single chapter if none are detected
    (common for short stories).
    """
    pattern = re.compile(
        r"^[ \t]*(CHAPTER|Chapter|PART|Part|BOOK|Book|LETTER|Letter)"
        r"\s+[\dIVXivxA-Za-z]+[.\s]?.*$",
        re.MULTILINE,
    )

    matches = list(pattern.finditer(text))

    if not matches:
        return [Chapter(title="Full Text", text=text.strip(), index=0)]

    chapters = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        block = text[start:end].strip()
        lines = block.splitlines()

        title = next((l.strip() for l in lines if l.strip()), f"Chapter {i + 1}")
        body = "\n".join(lines[1:]).strip()

        if body:
            chapters.append(Chapter(title=title, text=body, index=i))

    return chapters


# ── CLI demo ───────────────────────────────────────────────────────────────────
# testing
if __name__ == "__main__":
    print("Available Christie titles on Project Gutenberg:")
    print("-" * 55)
    for key, entry in CATALOGUE.items():
        notes = f"  ← {entry['notes']}" if entry.get("notes") else ""
        print(f"  [{entry['year']}] {entry['title']}{notes}")

    print(f"\nFetching all {len(christie_novels())} novels ...\n")
    books = fetch_batch(christie_novels())

    print("\nSummary:")
    print("-" * 55)
    for book in sorted(books, key=lambda b: b.year):
        print(book)
