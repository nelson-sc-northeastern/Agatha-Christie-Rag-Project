"""
pipeline_singleton.py
----------------------
Holds the single global ChristiePipeline instance for the Django app.

Pipeline setup (fetching, chunking, embedding) can take ~5 minutes on first
run, so it must never block a request thread. start_setup() launches it on
a background thread; the frontend polls /api/status/ until it flips to
"ready" or "error".

Thread-safety: all reads/writes to _state go through _lock. The pipeline
object itself is only ever read after status == "ready", at which point it
is fully constructed and safe to use from multiple request threads
(ChristieVectorStore and Ollama calls are stateless per-request).
"""

import threading
from rag_pipeline import ChristiePipeline

_lock = threading.Lock()

_state = {
    "status": "idle",      # idle | loading | ready | error
    "pipeline": None,      # ChristiePipeline | None
    "error": None,         # str | None
}


def get_state() -> dict:
    """Snapshot of current state. Safe to call from any thread."""
    with _lock:
        return dict(_state)


def get_pipeline():
    """Return the ready pipeline, or None if not yet ready."""
    with _lock:
        return _state["pipeline"]


def start_setup(force_rebuild: bool = False) -> None:
    """
    Kick off pipeline setup on a background thread.
    Safe to call multiple times — only the first call (while idle) starts
    a thread; subsequent calls while loading/ready are no-ops.
    """
    with _lock:
        if _state["status"] in ("loading", "ready"):
            return
        _state["status"] = "loading"
        _state["error"] = None

    thread = threading.Thread(target=_run_setup, args=(force_rebuild,), daemon=True)
    thread.start()


def _run_setup(force_rebuild: bool) -> None:
    try:
        pipeline = ChristiePipeline()
        pipeline.setup(force_rebuild=force_rebuild)
        with _lock:
            _state["pipeline"] = pipeline
            _state["status"] = "ready"
    except Exception as e:
        with _lock:
            _state["status"] = "error"
            _state["error"] = str(e)
