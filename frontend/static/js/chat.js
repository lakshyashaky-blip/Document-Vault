/**
 * "Ask this document" chat: streaming answers (Server-Sent Events), numbered
 * citations with the source passage, and follow-up questions via chat history.
 * Depends on document.js (docId, jumpToPage) being loaded first.
 */
(function () {
  const thread = document.getElementById("chat-thread");
  const input = document.getElementById("question-input");
  const askBtn = document.getElementById("ask-btn");
  const stopBtn = document.getElementById("stop-btn");
  const clearBtn = document.getElementById("clear-chat-btn");
  const suggestions = document.getElementById("suggestions");

  const STORAGE_KEY = `vault-chat-${docId}`;
  let history = [];            // [{role: "user"|"assistant", content}] sent with each question
  let controller = null;       // AbortController for the in-flight request

  // ---------- helpers ----------

  function esc(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  // Escape first, then turn **bold** and [n] markers into safe HTML.
  function renderAnswer(text) {
    return esc(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\[(\d{1,2})\]/g, '<button class="cite" data-n="$1" title="Show source $1">$1</button>');
  }

  function saveHistory() {
    try { sessionStorage.setItem(STORAGE_KEY, JSON.stringify(history)); } catch (e) { /* storage unavailable */ }
  }

  function updateChrome() {
    const hasChat = history.length > 0 || thread.children.length > 0;
    clearBtn.style.display = hasChat ? "" : "none";
    suggestions.style.display = hasChat ? "none" : "";
  }

  function scrollToBottom() {
    thread.scrollTop = thread.scrollHeight;
  }

  function setBusy(busy) {
    askBtn.style.display = busy ? "none" : "";
    stopBtn.style.display = busy ? "" : "none";
    input.disabled = busy;
    if (!busy) input.focus();
  }

  // ---------- message DOM ----------

  function addUserMessage(text) {
    const el = document.createElement("div");
    el.className = "msg msg-user";
    el.textContent = text;
    thread.appendChild(el);
    scrollToBottom();
  }

  function addAssistantShell() {
    const el = document.createElement("div");
    el.className = "msg msg-assistant";
    el.innerHTML = `
      <div class="answer-block"><span class="spinner"></span>Searching this document…</div>
      <div class="msg-note"></div>
      <div class="sources"></div>`;
    thread.appendChild(el);
    scrollToBottom();
    return {
      root: el,
      answer: el.querySelector(".answer-block"),
      note: el.querySelector(".msg-note"),
      sources: el.querySelector(".sources"),
    };
  }

  function renderSources(shell, sources) {
    if (!sources || !sources.length) { shell.sources.innerHTML = ""; return; }
    shell.sources.innerHTML = `
      <div class="sources-title">Sources</div>
      ${sources.map((s) => `
        <details class="source" id="src-${shell.id}-${s.n}" data-n="${s.n}">
          <summary>
            <span class="cite static">${s.n}</span>
            <span class="src-file">${esc(s.filename)}</span>
            <span class="src-page">p. ${s.page}</span>
            ${s.similarity != null ? `<span class="src-score" title="Embedding similarity">${Math.round(s.similarity * 100)}% match</span>` : ""}
          </summary>
          <blockquote>${esc(s.excerpt)}</blockquote>
          <button class="btn-ghost btn-small jump" data-page="${s.page}">Jump to page ${s.page}</button>
        </details>`).join("")}`;
  }

  function markCited(shell, cited) {
    (cited || []).forEach((n) => {
      const el = shell.sources.querySelector(`.source[data-n="${n}"]`);
      if (el) el.classList.add("cited");
    });
  }

  // Clicking a citation badge or a "Jump to page" button (event delegation on the thread)
  thread.addEventListener("click", (e) => {
    const cite = e.target.closest(".cite[data-n]");
    if (cite) {
      const msg = cite.closest(".msg-assistant");
      const target = msg && msg.querySelector(`.source[data-n="${cite.dataset.n}"]`);
      if (target) {
        target.open = true;
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        target.classList.remove("flash");
        void target.offsetWidth;
        target.classList.add("flash");
      }
      return;
    }
    const jump = e.target.closest(".jump");
    if (jump && typeof jumpToPage === "function") jumpToPage(Number(jump.dataset.page));
  });

  // ---------- SSE parsing ----------

  async function* readEvents(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        let event = "message";
        let data = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data += line.slice(5).trim();
        }
        if (data) yield { event, data: JSON.parse(data) };
      }
    }
  }

  // ---------- asking ----------

  let messageCounter = 0;

  async function ask(question) {
    question = question.trim();
    if (!question || controller) return;

    input.value = "";
    addUserMessage(question);
    const shell = addAssistantShell();
    shell.id = ++messageCounter;
    updateChrome();
    setBusy(true);

    controller = new AbortController();
    let text = "";
    let finished = false;

    try {
      const res = await fetch("/api/rag/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        signal: controller.signal,
        body: JSON.stringify({ question, document_id: docId, history }),
      });

      if (res.status === 401) { window.location.href = "/index.html"; return; }

      if (!res.ok) {                                   // validation / config errors come back as JSON
        const data = await res.json().catch(() => ({}));
        shell.answer.textContent = data.error || "Something went wrong";
        shell.answer.classList.add("is-error");
        return;
      }

      for await (const { event, data } of readEvents(res)) {
        if (event === "sources") {
          renderSources(shell, data.sources);
        } else if (event === "token") {
          text += data.text;
          shell.answer.innerHTML = renderAnswer(text);
          scrollToBottom();
        } else if (event === "done") {
          finished = true;
          text = data.answer || text;
          shell.answer.innerHTML = renderAnswer(text);
          if (data.sources && data.sources.length) renderSources(shell, data.sources);  // whole-document mode: cited pages only
          markCited(shell, data.cited);
          if (data.grounded !== false && data.note) shell.note.textContent = data.note;
          if (data.grounded === false) {
            shell.answer.classList.add("is-unsure");
            const r = data.retrieval;
            shell.note.textContent = r
              ? `Nothing in the document scored high enough to answer from (best match ${Math.round(r.best_similarity * 100)}%).`
              : "";
          }
          history.push({ role: "user", content: question }, { role: "assistant", content: text });
          saveHistory();
        } else if (event === "error") {
          finished = true;
          shell.answer.textContent = data.error;
          shell.answer.classList.add("is-error");
        }
      }
      if (!finished && !text) {
        shell.answer.textContent = "The connection closed before an answer arrived. Please try again.";
        shell.answer.classList.add("is-error");
      }
    } catch (err) {
      if (err.name === "AbortError") {
        shell.note.textContent = "Stopped.";
        if (!text) shell.answer.textContent = "(stopped)";
        else shell.answer.innerHTML = renderAnswer(text);
      } else {
        shell.answer.textContent = "Could not reach the server. Please try again.";
        shell.answer.classList.add("is-error");
      }
    } finally {
      controller = null;
      setBusy(false);
      scrollToBottom();
    }
  }

  // ---------- wiring ----------

  askBtn.addEventListener("click", () => ask(input.value));
  stopBtn.addEventListener("click", () => controller && controller.abort());
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) ask(input.value); });
  suggestions.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (chip) ask(chip.dataset.q);
  });
  clearBtn.addEventListener("click", () => {
    if (controller) controller.abort();
    history = [];
    thread.innerHTML = "";
    try { sessionStorage.removeItem(STORAGE_KEY); } catch (e) { /* ignore */ }
    updateChrome();
  });

  // Restore the conversation after a page refresh (text only; sources aren't re-fetched).
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || "[]");
    if (Array.isArray(saved)) {
      history = saved;
      for (const m of saved) {
        if (m.role === "user") addUserMessage(m.content);
        else {
          const shell = addAssistantShell();
          shell.answer.innerHTML = renderAnswer(m.content);
        }
      }
    }
  } catch (e) { /* ignore corrupt storage */ }
  updateChrome();
})();
