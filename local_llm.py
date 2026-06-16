"""
local_llm.py
------------
Local Mistral integration via Ollama for the Christie RAG project.
Can change model by changing parameters, mistral was best model for use case.

Setup (one-time):
    1. Install Ollama:       https://ollama.com/download
    2. Pull Mistral:         ollama pull mistral
    3. Install Python deps:  pip install ollama langchain-ollama
"""

import ollama
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate


# ── Config ─────────────────────────────────────────────────────────────────────
DEFAULT_MODEL = "mistral" # can change this based on preference

# Tune these for parameters based on preferences:
GENERATION_CONFIG = {
    "temperature": 0.0, #default 0 for determinism
    "num_predict": 512, #max tokens to generate
    "top_p": 0.9,
    "repeat_penalty": 1.1,
}


# ── Model check ───────────────────────────────────────────────────────────────
def check_ollama() -> bool:
    """
    Verify Ollama is running and the model is available.
    Run this before starting your app.
    """
    try:
        models = ollama.list()
        available = [m.model for m in models.models]
        print(f"Ollama is running. Available models: {available}")

        if not any(DEFAULT_MODEL in m for m in available):
            print(f"\n[!] '{DEFAULT_MODEL}' not found. Pull it with:")
            print(f"      ollama pull {DEFAULT_MODEL}")
            return False

        print(f"[✓] '{DEFAULT_MODEL}' is ready.")
        return True
    #can't find default model 
    except Exception as e:
        print(f"[✗] Ollama not reachable: {e}")
        print("    Make sure Ollama is running: https://ollama.com/download")
        return False


# ── Direct Ollama client (low-level) ──────────────────────────────────────────
def ask(question: str, context: str = "", model: str = DEFAULT_MODEL) -> str:
    """
    Send a single question to Mistral with optional context.

    This is the low-level path — use the RAG-aware functions below
    for the full pipeline.

    Usage:
        answer = ask("Who is Hercule Poirot?")
        print(answer)
    """
    #ensure model follows literary assistant behavior using prompt injection
    if context:
        prompt = f"""You are a literary assistant specialising in Agatha Christie's work.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough context to answer that."

Context:
{context}

Question: {question}

Answer:"""
    else:
        prompt = f"""You are a literary assistant specialising in Agatha Christie's work.
Answer the following question concisely and accurately.

Question: {question}

Answer:"""

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options=GENERATION_CONFIG,
    )
    return response["message"]["content"].strip()


# ── LangChain integration (recommended for the RAG pipeline) ──────────────────
def build_llm(model: str = DEFAULT_MODEL) -> OllamaLLM:
    """
    Build a LangChain-compatible LLM instance.
    Pass this into your retrieval chain.
    Model used parameters as specified at top of file.
    Usage:
        llm = build_llm()
        answer = llm.invoke("Who killed Roger Ackroyd?")
    """
    return OllamaLLM(
        model=model,
        temperature=GENERATION_CONFIG["temperature"],
        num_predict=GENERATION_CONFIG["num_predict"],
        top_p=GENERATION_CONFIG["top_p"],
        repeat_penalty=GENERATION_CONFIG["repeat_penalty"],
    )


# ── RAG prompt template ────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a literary assistant specialising in Agatha Christie's novels.
Answer the question using ONLY the passages provided below.
For each claim, mention the book and chapter it came from.
If the context does not contain the answer, say so clearly — do not guess.

---
{context}
---

Question: {question}

Answer:""",
)


def build_rag_chain(retriever, model: str = DEFAULT_MODEL):
    """
    Build a full RAG chain: retriever → prompt → Mistral → answer.

    Args:
        retriever: a LangChain retriever (e.g. from your Chroma vector store)
        model:     Ollama model name

    Usage:
        chain = build_rag_chain(vectorstore.as_retriever())
        result = chain.invoke("Why does Poirot value order and method?")
        print(result["answer"])
    """
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser

    llm = build_llm(model)

    def format_docs(docs) -> str:
        parts = []
        for doc in docs:
            meta = doc.metadata
            header = f"[{meta.get('title', 'Unknown')} — {meta.get('chapter', 'Unknown chapter')}]"
            parts.append(f"{header}\n{doc.page_content}")
        return "\n\n".join(parts)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


# ── Streaming (for a responsive UI) ───────────────────────────────────────────
def stream_answer(question: str, context: str = "", model: str = DEFAULT_MODEL):
    """
    Stream Mistral's response token by token.
    Useful for a Streamlit or FastAPI frontend.

    Usage:
        for token in stream_answer("What is Poirot's method?", context):
            print(token, end="", flush=True)
    """
    prompt = RAG_PROMPT.format(context=context, question=question) if context else question

    for chunk in ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options=GENERATION_CONFIG,
        stream=True,
    ):
        yield chunk["message"]["content"]


# ── GPU sanity check ───────────────────────────────────────────────────────────
def check_gpu_usage():
    """
    Print GPU memory usage after loading the model.
    Requires nvidia-smi to be on your PATH (it will be on Windows/Linux with NVIDIA drivers).
    """
    import subprocess
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        name, used, total, util = result.stdout.strip().split(", ")
        print(f"GPU: {name}")
        print(f"  VRAM: {int(used):,} MB used / {int(total):,} MB total")
        print(f"  Utilisation: {util}%")
    except FileNotFoundError:
        print("nvidia-smi not found — skipping GPU check.")


# ── CLI demo ───────────────────────────────────────────────────────────────────
# for testing local model is working
if __name__ == "__main__":
    print("=" * 55)
    print("Checking Ollama setup ...")
    print("=" * 55)

    if not check_ollama():
        exit(1)

    check_gpu_usage()

    print("\n" + "=" * 55)
    print("Test query (no RAG context) ...")
    print("=" * 55)
    answer = ask("Who is Hercule Poirot and what is his most famous trait?")
    print(f"\nAnswer:\n{answer}")

    print("\n" + "=" * 55)
    print("Test query (with RAG context) ...")
    print("=" * 55)
    fake_context = """[The Mysterious Affair at Styles — Chapter 1]
    Poirot was an extraordinary little man. He was hardly more than five feet,
    four inches, but carried himself with great dignity. His head was exactly
    the shape of an egg. His moustaches were very stiff and military."""

    answer = ask(
        question="What does Poirot look like?",
        context=fake_context,
    )
    print(f"\nAnswer:\n{answer}")

    print("\n" + "=" * 55)
    print("Streaming test ...")
    print("=" * 55)
    print("\nAnswer (streaming):\n")
    for token in stream_answer("What makes Agatha Christie's mysteries unique?"):
        print(token, end="", flush=True)
    print()
