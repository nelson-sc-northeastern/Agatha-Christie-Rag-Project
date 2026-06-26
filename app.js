/**
 * app.js
 * ------
 * Drives the Christie Archive board:
 *   - polls /api/status/ until the pipeline is ready
 *   - populates the book filter once ready
 *   - submits questions to /api/ask/ and streams the answer onto the board
 *   - renders sources as "exhibit" stamps under each answer
 */

(function () {
  "use strict";

  // ── DOM refs ─────────────────────────────────────────────────────────
  const statusIndicator = document.getElementById("status-indicator");
  const statusText       = document.getElementById("status-text");
  const corkboard        = document.getElementById("corkboard");
  const emptyState       = document.getElementById("empty-state");

  const filterBook       = document.getElementById("filter-book");
  const filterSeries     = document.getElementById("filter-series");
  const filterYearFrom   = document.getElementById("filter-year-from");
  const filterYearTo     = document.getElementById("filter-year-to");
  const filterK          = document.getElementById("filter-k");
  const kValueLabel      = document.getElementById("k-value");

  const queryForm        = document.getElementById("query-form");
  const questionInput    = document.getElementById("question-input");
  const askBtn           = document.getElementById("ask-btn");
  const clearBtn         = document.getElementById("clear-btn");
  const leadButtons      = document.querySelectorAll(".lead");

  const SOURCE_DELIMITER = "\n@@@SOURCES@@@\n";

  let pipelineReady = false;
  let requestInFlight = false;

  // ── CSRF helper (standard Django pattern) ──────────────────────────────

  function getCookie(name) {
    const match = document.cookie.match(
      new RegExp("(^| )" + name + "=([^;]+)")
    );
    return match ? decodeURIComponent(match[2]) : null;
  }

  function csrfHeaders() {
    return { "X-CSRFToken": getCookie("csrftoken") };
  }

  // ── Status polling ──────────────────────────────────────────────────────

  async function pollStatus() {
    try {
      const res = await fetch("/api/status/");
      const data = await res.json();
      applyStatus(data);

      if (data.status === "idle") {
        // Kick off setup automatically, mirroring the old Streamlit auto-load.
        await fetch("/api/setup/", { method: "POST", headers: csrfHeaders() });
        setTimeout(pollStatus, 1500);
      } else if (data.status === "loading") {
        setTimeout(pollStatus, 2000);
      }
      // "ready" and "error" stop polling.
    } catch (err) {
      statusText.textContent = "could not reach the archive";
      statusIndicator.dataset.state = "error";
      setTimeout(pollStatus, 4000);
    }
  }

  function applyStatus(data) {
    statusIndicator.dataset.state = data.status;

    if (data.status === "idle") {
      statusText.textContent = "preparing to open the archive…";
    } else if (data.status === "loading") {
      statusText.textContent = "indexing the archive — first run takes a few minutes…";
    } else if (data.status === "ready") {
      const stats = data.stats || {};
      statusText.textContent =
        `ready — ${stats.total_chunks ?? "?"} passages across ${stats.books_indexed ?? "?"} books`;
      if (!pipelineReady) {
        pipelineReady = true;
        onPipelineReady();
      }
    } else if (data.status === "error") {
      statusText.textContent = `setup failed — ${data.error || "unknown error"}`;
    }
  }

  async function onPipelineReady() {
    askBtn.disabled = false;
    try {
      const res = await fetch("/api/books/");
      const data = await res.json();
      for (const title of data.books || []) {
        const opt = document.createElement("option");
        opt.value = title;
        opt.textContent = title;
        filterBook.appendChild(opt);
      }
    } catch (err) {
      // Non-fatal — the "All books" option still works.
    }
  }

  // ── Filter UI wiring ─────────────────────────────────────────────────

  filterK.addEventListener("input", () => {
    kValueLabel.textContent = filterK.value;
  });

  leadButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      questionInput.value = btn.dataset.q;
      queryForm.requestSubmit();
    });
  });

  clearBtn.addEventListener("click", () => {
    corkboard.innerHTML = "";
    corkboard.appendChild(emptyState);
  });

  // ── Card rendering ───────────────────────────────────────────────────

  function pinQuestionCard(question) {
    const exchange = document.createElement("div");
    exchange.className = "exchange";

    const card = document.createElement("div");
    card.className = "card card--question";
    card.innerHTML = `
      <p class="card__label">Q —</p>
      <p class="card__text"></p>
    `;
    card.querySelector(".card__text").textContent = question;

    exchange.appendChild(card);
    corkboard.appendChild(exchange);
    corkboard.scrollTop = corkboard.scrollHeight;
    return exchange;
  }

  function pinAnswerCard(exchange) {
    const card = document.createElement("div");
    card.className = "card card--answer";
    card.innerHTML = `<p class="card__text is-streaming"></p>`;
    exchange.appendChild(card);
    corkboard.scrollTop = corkboard.scrollHeight;
    return card.querySelector(".card__text");
  }

  function renderExhibits(exchange, sources) {
    if (!sources || sources.length === 0) return;

    const seen = new Set();
    const unique = sources.filter((s) => {
      const key = s.book + "—" + s.chapter;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });

    const container = document.createElement("div");
    container.className = "exhibits";
    unique.forEach((s, i) => {
      const label = String.fromCharCode(65 + i); // A, B, C, ...
      const tag = document.createElement("span");
      tag.className = "exhibit";
      tag.innerHTML =
        `<b>Exhibit ${label}</b>${escapeHtml(s.book)} — ${escapeHtml(s.chapter)}` +
        `<span class="score">${s.score.toFixed(2)}</span>`;
      container.appendChild(tag);
    });
    exchange.appendChild(container);
    corkboard.scrollTop = corkboard.scrollHeight;
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  // ── Ask flow (streaming) ─────────────────────────────────────────────

  async function submitQuestion(question) {
    if (requestInFlight) return;
    requestInFlight = true;
    askBtn.disabled = true;

    if (emptyState.parentNode === corkboard) {
      corkboard.removeChild(emptyState);
    }

    const exchange = pinQuestionCard(question);
    const answerEl = pinAnswerCard(exchange);

    const body = {
      question,
      k:             Number(filterK.value),
      book_filter:   filterBook.value || null,
      series_filter: filterSeries.value || null,
      year_from:     filterYearFrom.value || null,
      year_to:       filterYearTo.value || null,
    };

    try {
      const res = await fetch("/api/ask/", {
        method: "POST",
        headers: Object.assign(
          { "Content-Type": "application/json" },
          csrfHeaders()
        ),
        body: JSON.stringify(body),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        answerEl.textContent = `Couldn't get an answer — ${errData.error || res.statusText}`;
        answerEl.classList.remove("is-streaming");
        return;
      }

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        const delimiterIndex = buffer.indexOf(SOURCE_DELIMITER);
        if (delimiterIndex !== -1) {
          // Everything before the delimiter is remaining answer text.
          answerEl.textContent += buffer.slice(0, delimiterIndex);
          buffer = buffer.slice(delimiterIndex + SOURCE_DELIMITER.length);
          continue;
        }

        answerEl.textContent += buffer;
        buffer = "";
        corkboard.scrollTop = corkboard.scrollHeight;
      }

      answerEl.classList.remove("is-streaming");

      // Whatever remains in buffer (or arrived in the final chunk) is the
      // JSON sources payload.
      try {
        const sources = JSON.parse(buffer);
        renderExhibits(exchange, sources);
      } catch (e) {
        // No valid sources JSON — leave the answer without exhibit tags.
      }
    } catch (err) {
      answerEl.textContent = "Connection lost while waiting for an answer.";
      answerEl.classList.remove("is-streaming");
    } finally {
      requestInFlight = false;
      askBtn.disabled = false;
    }
  }

  queryForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const question = questionInput.value.trim();
    if (!question) return;
    questionInput.value = "";
    submitQuestion(question);
  });

  // ── Init ──────────────────────────────────────────────────────────────

  askBtn.disabled = true;
  pollStatus();
})();
