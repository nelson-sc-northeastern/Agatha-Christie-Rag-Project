"""
app.py
------
Streamlit UI for the Agatha Christie RAG assistant.

Run:
    streamlit run app.py

The app initialises the pipeline on first load, which takes ~5 minutes
if the vector store doesn't exist yet. Subsequent loads take ~5 seconds.
"""

import streamlit as st
from rag_pipeline import ChristiePipeline, Answer
from vector_store import store_exists


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Christie AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* softer background */
    .stApp { background-color: #1a1a2e; }

    /* chat message bubbles */
    .user-bubble {
        background: #16213e;
        border-left: 3px solid #e94560;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #eaeaea;
    }
    .assistant-bubble {
        background: #0f3460;
        border-left: 3px solid #e2b96f;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #eaeaea;
    }

    /* source pill */
    .source-pill {
        display: inline-block;
        background: #16213e;
        border: 1px solid #e2b96f55;
        border-radius: 20px;
        padding: 3px 10px;
        margin: 3px 3px;
        font-size: 0.78em;
        color: #e2b96f;
    }

    /* sidebar tweaks */
    section[data-testid="stSidebar"] { background-color: #16213e; }
    .stTextInput > div > input { background-color: #0f3460 !important; color: #eaeaea !important; }

    /* hide default streamlit menu */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "pipeline":    None,
        "ready":       False,
        "chat":        [],      # list of {"role": "user"|"assistant", "content": str, "sources": list}
        "setup_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Pipeline initialisation ────────────────────────────────────────────────────
def _load_pipeline():
    with st.spinner("Setting up the pipeline — this takes ~5 min on first run ..."):
        try:
            pipeline = ChristiePipeline()
            pipeline.setup()
            st.session_state.pipeline = pipeline
            st.session_state.ready    = True
            st.session_state.setup_error = None
        except Exception as e:
            st.session_state.setup_error = str(e)
            st.session_state.ready = False


# ── Sidebar ────────────────────────────────────────────────────────────────────
def _render_sidebar():
    with st.sidebar:
        st.markdown("## Christie AI")
        st.caption("Powered by Mistral · ChromaDB · Sentence-Transformers")
        st.divider()

        # Status
        if st.session_state.ready:
            pipeline = st.session_state.pipeline
            stats    = pipeline.stats()
            st.success("Pipeline ready")
            st.metric("Books indexed", stats["books_indexed"])
            st.metric("Total chunks",  stats["total_chunks"])
        else:
            st.warning("Pipeline not loaded")
            if st.button("Load pipeline", use_container_width=True):
                _load_pipeline()
                st.rerun()

        st.divider()

        # Search filters
        st.markdown("#### Search filters")
        st.caption("Leave blank to search all books.")

        book_options = ["(all books)"]
        if st.session_state.ready:
            book_options += st.session_state.pipeline.books()

        selected_book = st.selectbox("Book", book_options)
        book_filter   = None if selected_book == "(all books)" else selected_book

        series_filter = st.selectbox(
            "Series",
            ["(all)", "poirot", "tommy", "standalone", "quin"],
        )
        series_filter = None if series_filter == "(all)" else series_filter

        col1, col2 = st.columns(2)
        year_from = col1.number_input("From year", min_value=1900, max_value=1940,
                                      value=None, placeholder="any")
        year_to   = col2.number_input("To year",   min_value=1900, max_value=1940,
                                      value=None, placeholder="any")

        k = st.slider("Passages retrieved (k)", min_value=2, max_value=10, value=5)

        st.divider()

        # Suggested questions
        st.markdown("#### Suggested questions")
        suggestions = [
            "How does Poirot use his little grey cells?",
            "What is the relationship between Poirot and Hastings?",
            "How does Christie use red herrings?",
            "Describe Poirot's physical appearance.",
            "How does Tommy and Tuppence's partnership work?",
            "What makes Poirot's method of detection unique?",
        ]
        for q in suggestions:
            if st.button(q, use_container_width=True, key=f"suggest_{q[:30]}"):
                _submit_question(q, k, book_filter, series_filter,
                                 year_from if year_from is not None else None, year_to if year_to is not None else None)
                st.rerun()

        st.divider()

        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat = []
            st.rerun()

        return k, book_filter, series_filter, year_from if year_from is not None else None, year_to if year_to is not None else None


# ── Chat helpers ───────────────────────────────────────────────────────────────
def _submit_question(question, k, book_filter, series_filter, year_from, year_to):
    """Add a user message and stream the assistant reply into session state."""
    if not st.session_state.ready:
        st.warning("Pipeline not ready — click 'Load pipeline' in the sidebar.")
        return

    st.session_state.chat.append({
        "role": "user", "content": question, "sources": []
    })

    pipeline  = st.session_state.pipeline
    tokens    = []
    sources   = []

    # Collect the full streamed answer
    for item in pipeline.stream(
        question, k=k,
        book_filter=book_filter,
        series_filter=series_filter,
        year_from=year_from,
        year_to=year_to,
    ):
        if isinstance(item, list):
            sources = item
        else:
            tokens.append(item)

    st.session_state.chat.append({
        "role":    "assistant",
        "content": "".join(tokens),
        "sources": sources,
    })


def _render_sources(sources):
    """Render source pills below an assistant message."""
    if not sources:
        return
    seen   = set()
    unique = []
    for s in sources:
        key = s.citation()
        if key not in seen:
            seen.add(key)
            unique.append(s)

    pills = "".join(
        f'<span class="source-pill"> {s.citation()} '
        f'<span style="opacity:0.6">· {s.score:.2f}</span></span>'
        for s in unique
    )
    st.markdown(pills, unsafe_allow_html=True)


# ── Main layout ────────────────────────────────────────────────────────────────
def main():
    k, book_filter, series_filter, year_from, year_to = _render_sidebar()

    # Auto-load on first visit
    if not st.session_state.ready and st.session_state.setup_error is None:
        _load_pipeline()
        st.rerun()

    # Error state
    if st.session_state.setup_error:
        st.error(f"Pipeline setup failed: {st.session_state.setup_error}")
        st.info("Make sure Ollama is running (`ollama serve`) and Mistral is pulled (`ollama pull mistral`).")
        return

    # Header
    st.markdown("# Ask Agatha Christie")
    st.caption(
        "Ask anything about Christie's novels — characters, plots, methods, themes. "
        "Answers are grounded in the actual text."
    )

    # Chat history
    for msg in st.session_state.chat:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-bubble"> {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="assistant-bubble"> {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            _render_sources(msg.get("sources", []))

    st.divider()

    # Input area
    if st.session_state.ready:
        with st.form("question_form", clear_on_submit=True):
            col1, col2 = st.columns([5, 1])
            question = col1.text_input(
                "question",
                placeholder="Ask about Christie's books ...",
                label_visibility="collapsed",
            )
            submitted = col2.form_submit_button("Ask →", use_container_width=True)

        if submitted and question.strip():
            with st.spinner("Thinking ..."):
                _submit_question(
                    question.strip(), k,
                    book_filter, series_filter,
                    year_from, year_to,
                )
            st.rerun()
    else:
        st.info("Load the pipeline using the sidebar button to start asking questions.")


if __name__ == "__main__":
    main()
