# Christie RAG Pipeline

A Retrieval-Augmented Generation system for Agatha Christie's novels.
Ask questions about characters, plots, and themes — every answer is grounded
in passages from the actual text, with citations.

**Stack:** Mistral 7B (local via Ollama) · ChromaDB · Sentence-Transformers · Streamlit

---

## Features

- 14 Agatha Christie titles from Project Gutenberg (9 novels + 5 short story collections)
- Fully local — no API keys, no cloud costs, runs on your own GPU
- Semantic search with optional filters by book, series, or publication year
- Streaming answers with inline source citations
- Persistent vector store — books only need to be embedded once (~5 min first run)

---

## Project structure

```
.
├── gutenberg_fetcher.py   # fetch and parse Christie books from Project Gutenberg
├── chunker.py             # split chapters into overlapping token-sized chunks
├── vector_store.py        # embed chunks and manage the ChromaDB store
├── local_llm.py           # Mistral via Ollama, LangChain integration
├── rag_pipeline.py        # connects retrieval + generation end-to-end
├── app.py                 # Streamlit chat UI
└── requirements.txt
```

---

## Setup

**Requirements:** Python 3.10+, NVIDIA GPU (8GB+ VRAM recommended)

### 1. Install Ollama

Download from [ollama.com/download](https://ollama.com/download) and install.
Then pull Mistral:

```bash
ollama pull mistral
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

On first launch the app will:
1. Fetch all 14 Christie books from Project Gutenberg (~2 min)
2. Chunk and embed them into ChromaDB (~3 min on GPU)

Subsequent launches load from disk in ~5 seconds.


## Usage (Python API)

```python
from rag_pipeline import ChristiePipeline

pipeline = ChristiePipeline()
pipeline.setup()   # builds or loads vector store

# Blocking answer
answer = pipeline.ask("How does Poirot use his little grey cells?")
print(answer.text)
print(answer.cited_sources)

# With filters
answer = pipeline.ask(
    "How is the murder committed?",
    book_filter="The Murder of Roger Ackroyd",
    k=6,
)

# Streaming (for a UI)
for item in pipeline.stream("What is Hastings like?"):
    if isinstance(item, list):
        sources = item   # final yield is always the source list
    else:
        print(item, end="", flush=True)
```

---

## Configuration

Key settings at the top of each file:

| File | Setting | Default | Description |
|---|---|---|---|
| `chunker.py` | `CHUNK_SIZE` | 400 | Target tokens per chunk |
| `chunker.py` | `CHUNK_OVERLAP` | 75 | Token overlap between chunks |
| `vector_store.py` | `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-Transformers model |
| `vector_store.py` | `EMBED_BATCH_SIZE` | 64 | Chunks per embedding batch |
| `local_llm.py` | `DEFAULT_MODEL` | `mistral` | Ollama model name |
| `rag_pipeline.py` | `DEFAULT_K` | 5 | Passages retrieved per query |

### Switching embedding models

Higher-quality alternatives (larger download, better retrieval):

```python
# in vector_store.py
EMBEDDING_MODEL = "all-mpnet-base-v2"          # 768-dim, ~420MB
EMBEDDING_MODEL = "multi-qa-mpnet-base-dot-v1" # tuned for Q&A, ~420MB
```

After changing the model, rebuild the store:

```python
from vector_store import build_store
store = build_store(chunks, overwrite=True)
```

### Switching LLM models

If you want to switch the models the code is designed for modularity

```python
# in local_llm.py or at pipeline creation
pipeline = ChristiePipeline(model="llama3.2")   # faster
pipeline = ChristiePipeline(model="gemma2")     # good reasoning
```

---

## Eval
Project went well passages retrieved by the model in all test cases properly answered the query.
Model performed well irrespective of input, more niche questions led to slightly longer processing time.
Guardrails to prevent model from answering questions irrelevant to RAG.
