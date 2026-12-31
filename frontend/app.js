/* ============================================================================
   RAG-PDF-Assistant — Frontend Logic (Vanilla ES6, zero build step)
   Handles auto-indexing PDF upload, NDJSON token streaming, clickable [n]
   citations, Evidence Inspector, Pipeline Telemetry, and Light/Dark theme.
   ============================================================================ */

(() => {
  "use strict";

  const state = {
    engine: "chroma",
    uploadMode: "replace",
    engines: {},
    models: [],
    selectedModel: "openai/gpt-oss-20b",
    topK: 4,
    temperature: 0.2,
    chunkSize: 1000,
    chunkOverlap: 50,
    currentSources: [],
    abortController: null,
    isStreaming: false,
    isUploading: false,
  };

  const $ = (id) => document.getElementById(id);

  // Random ID for this tab, so the server keeps its uploads apart from other visitors'.
  function loadSessionId() {
    try {
      const saved = sessionStorage.getItem("rag-session-id");
      if (saved) return saved;
    } catch { /* storage blocked: use an ID that lasts until reload */ }
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    const id = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    try { sessionStorage.setItem("rag-session-id", id); } catch { /* ignore */ }
    return id;
  }

  const sessionHeaders = { "X-Session-ID": loadSessionId() };

  const el = {
    shell: $("appShell"),
    backdrop: $("mobileBackdrop"),
    openLeftBtn: $("openLeftBtn"),
    closeLeftBtn: $("closeLeftBtn"),
    toggleRightBtn: $("toggleRightBtn"),
    closeRightBtn: $("closeRightBtn"),
    themeToggleBtn: $("themeToggleBtn"),
    clearChatBtn: $("clearChatBtn"),
    apiStatusDot: $("apiStatusDot"),
    keyIndicator: $("keyIndicator"),
    embeddingModelTag: $("embeddingModelTag"),

    engineCards: () => document.querySelectorAll(".engine-card"),
    chromaBadge: $("chromaBadge"),
    chromaMeta: $("chromaMeta"),
    faissBadge: $("faissBadge"),
    faissMeta: $("faissMeta"),

    dropzone: $("dropzone"),
    pdfFileInput: $("pdfFileInput"),
    inlineUploadBtn: $("inlineUploadBtn"),
    uploadProgress: $("uploadProgress"),
    segBtns: () => document.querySelectorAll(".seg-btn"),

    activeModePill: $("activeModePill"),
    activeChunksText: $("activeChunksText"),
    activeSourcesList: $("activeSourcesList"),
    activePathNote: $("activePathNote"),
    resetDefaultBtn: $("resetDefaultBtn"),

    modelSelect: $("modelSelect"),
    topKSlider: $("topKSlider"),
    topKVal: $("topKVal"),
    tempSlider: $("tempSlider"),
    tempVal: $("tempVal"),
    chunkSizeSlider: $("chunkSizeSlider"),
    chunkSizeVal: $("chunkSizeVal"),
    chunkOverlapSlider: $("chunkOverlapSlider"),
    chunkOverlapVal: $("chunkOverlapVal"),

    topEnginePill: $("topEnginePill"),
    topModelPill: $("topModelPill"),
    topLatencyPill: $("topLatencyPill"),

    messagesViewport: $("messagesViewport"),
    messagesInner: $("messagesInner"),
    emptyState: $("emptyState"),
    chatForm: $("chatForm"),
    questionInput: $("questionInput"),
    sendBtn: $("sendBtn"),

    tabBtns: () => document.querySelectorAll(".tab-btn"),
    tabSources: $("tabSources"),
    tabPipeline: $("tabPipeline"),
    sourcesCount: $("sourcesCount"),
    sourcesEmpty: $("sourcesEmpty"),
    sourceList: $("sourceList"),

    metricRetrieval: $("metricRetrieval"),
    metricGeneration: $("metricGeneration"),
    metricTotal: $("metricTotal"),
    segRetrieval: $("segRetrieval"),
    segGeneration: $("segGeneration"),
    specEngine: $("specEngine"),
    specMode: $("specMode"),
    specModel: $("specModel"),
    specTopK: $("specTopK"),
    specChunk: $("specChunk"),
    specTemp: $("specTemp"),

    toastStack: $("toastStack"),
  };

  /* --------------------------------------------------------------------------
     Utilities: Toast, HTML Escape & Safe Markdown Renderer
     -------------------------------------------------------------------------- */

  function toast(message, kind = "info", duration = 3800) {
    const node = document.createElement("div");
    node.className = `toast ${kind}`;
    node.textContent = message;
    el.toastStack.appendChild(node);
    setTimeout(() => {
      node.style.opacity = "0";
      node.style.transform = "translateY(8px)";
      node.style.transition = "opacity 0.2s, transform 0.2s";
      setTimeout(() => node.remove(), 220);
    }, duration);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInlineMarkdown(text) {
    let html = escapeHtml(text);
    // Inline code
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold & italic
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    // Clickable citation badges like [1], [2] or [1, 2]
    html = html.replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})+)\]/g, (_, nums) =>
      nums.split(",").map((n) => `[${n.trim()}]`).join("")
    );
    html = html.replace(/\[(\d{1,2})\]/g, (_, num) => {
      return `<button type="button" class="cite-pill" data-cite="${num}" title="Inspect source ${num}">${num}</button>`;
    });
    return html;
  }

  function renderMarkdown(raw) {
    if (!raw) return "";
    const parts = raw.split(/(```[\s\S]*?```)/g);
    return parts
      .map((part) => {
        if (part.startsWith("```") && part.endsWith("```")) {
          const inner = part.slice(3, -3).replace(/^[a-zA-Z0-9_-]+\n/, "");
          return `<pre><code>${escapeHtml(inner.trimEnd())}</code></pre>`;
        }
        const lines = part.split("\n");
        let html = "";
        let inUl = false;
        let inOl = false;

        const closeLists = () => {
          if (inUl) { html += "</ul>"; inUl = false; }
          if (inOl) { html += "</ol>"; inOl = false; }
        };

        for (const rawLine of lines) {
          const line = rawLine.trimEnd();
          const trimmed = line.trim();
          if (!trimmed) {
            closeLists();
            continue;
          }
          const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
          if (heading) {
            closeLists();
            const lvl = heading[1].length;
            html += `<h${lvl}>${renderInlineMarkdown(heading[2])}</h${lvl}>`;
            continue;
          }
          const ul = trimmed.match(/^[-*]\s+(.+)$/);
          if (ul) {
            if (inOl) { html += "</ol>"; inOl = false; }
            if (!inUl) { html += "<ul>"; inUl = true; }
            html += `<li>${renderInlineMarkdown(ul[1])}</li>`;
            continue;
          }
          const ol = trimmed.match(/^\d+\.\s+(.+)$/);
          if (ol) {
            if (inUl) { html += "</ul>"; inUl = false; }
            if (!inOl) { html += "<ol>"; inOl = true; }
            html += `<li>${renderInlineMarkdown(ol[1])}</li>`;
            continue;
          }
          closeLists();
          html += `<p>${renderInlineMarkdown(trimmed)}</p>`;
        }
        closeLists();
        return html;
      })
      .join("");
  }

  function formatMs(ms) {
    if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
    if (ms < 1000) return `${ms} ms`;
    return `${(ms / 1000).toFixed(2)} s`;
  }

  function engineLabel(key) {
    return key === "faiss" ? "FAISS" : "ChromaDB";
  }

  /* --------------------------------------------------------------------------
     Theme & Responsive Drawers
     -------------------------------------------------------------------------- */

  function initTheme() {
    const saved = localStorage.getItem("rag-theme");
    const theme = saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.setAttribute("data-theme", theme);
  }

  function toggleTheme() {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("rag-theme", next);
  }

  function isDrawerViewport() {
    return window.innerWidth <= 1120;
  }

  function openInspector() {
    if (isDrawerViewport()) {
      el.shell.classList.add("mobile-right-open");
    } else {
      el.shell.classList.remove("right-collapsed");
    }
  }

  function toggleInspector() {
    if (isDrawerViewport()) {
      el.shell.classList.toggle("mobile-right-open");
    } else {
      el.shell.classList.toggle("right-collapsed");
    }
  }

  function closeDrawers() {
    el.shell.classList.remove("mobile-left-open", "mobile-right-open");
  }

  function switchTab(tabName) {
    el.tabBtns().forEach((b) => {
      const active = b.dataset.tab === tabName;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    el.tabSources.classList.toggle("active", tabName === "sources");
    el.tabPipeline.classList.toggle("active", tabName === "pipeline");
  }

  /* --------------------------------------------------------------------------
     Status & Config Rendering
     -------------------------------------------------------------------------- */

  function updateEngineCardUI(key, badgeEl, metaEl) {
    const info = state.engines[key];
    if (!info) return;
    if (!info.ready) {
      badgeEl.textContent = "Empty";
      metaEl.textContent = "No index yet";
    } else if (info.mode === "session") {
      badgeEl.textContent = "Session";
      metaEl.textContent = `${info.chunks} chunks`;
    } else {
      badgeEl.textContent = "Default";
      metaEl.textContent = info.chunks >= 0 ? `${info.chunks} chunks` : "Saved on disk";
    }
  }

  function renderStatus() {
    updateEngineCardUI("chroma", el.chromaBadge, el.chromaMeta);
    updateEngineCardUI("faiss", el.faissBadge, el.faissMeta);

    el.engineCards().forEach((card) => {
      const active = card.dataset.engine === state.engine;
      card.classList.toggle("active", active);
      card.setAttribute("aria-checked", String(active));
    });

    const cur = state.engines[state.engine];
    const label = engineLabel(state.engine);
    el.topEnginePill.textContent = label;
    el.topModelPill.textContent = state.selectedModel;

    if (cur) {
      const isSession = cur.mode === "session";
      el.activeModePill.textContent =
        cur.mode === "session" ? "Uploaded Session" : cur.mode === "default" ? "Default Index" : "Empty";
      el.activeModePill.classList.toggle("session", isSession);

      if (cur.chunks > 0) {
        el.activeChunksText.textContent = `${cur.chunks.toLocaleString()} chunks`;
      } else if (cur.ready && cur.chunks === -1) {
        el.activeChunksText.textContent = "Ready on disk";
      } else {
        el.activeChunksText.textContent = "0 chunks";
      }

      el.activeSourcesList.innerHTML = "";
      if (cur.sources && cur.sources.length > 0) {
        cur.sources.forEach((src) => {
          const li = document.createElement("li");
          li.textContent = src;
          li.title = src;
          el.activeSourcesList.appendChild(li);
        });
      } else {
        const li = document.createElement("li");
        li.className = "kb-empty";
        li.textContent = cur.ready
          ? "Saved FAISS index (filename resolves on first query)."
          : "Upload a PDF to create a session index.";
        el.activeSourcesList.appendChild(li);
      }

      el.resetDefaultBtn.hidden = !(isSession && cur.has_default);
      el.activePathNote.textContent = isSession
        ? "Isolated in-memory session — saved disk index is untouched."
        : cur.ready
        ? `Loaded from ${cur.index_path}`
        : "No persisted index found for this engine.";
    }

    renderSpecs();
  }

  function renderSpecs() {
    const cur = state.engines[state.engine];
    el.specEngine.textContent = engineLabel(state.engine);
    el.specMode.textContent = cur?.mode === "session" ? "Uploaded session" : cur?.ready ? "Default index" : "Empty";
    el.specModel.textContent = state.selectedModel;
    el.specTopK.textContent = String(state.topK);
    el.specChunk.textContent = `${state.chunkSize} / ${state.chunkOverlap}`;
    el.specTemp.textContent = state.temperature.toFixed(2);
  }

  function renderSources(sources) {
    state.currentSources = sources || [];
    el.sourcesCount.textContent = String(state.currentSources.length);
    el.sourceList.innerHTML = "";

    if (!state.currentSources.length) {
      el.sourcesEmpty.hidden = false;
      return;
    }
    el.sourcesEmpty.hidden = true;

    for (const src of state.currentSources) {
      const card = document.createElement("article");
      card.className = "source-card";
      card.dataset.sourceId = String(src.id);
      const pageLabel = src.page !== null && src.page !== undefined ? `p. ${src.page}` : "Doc";

      card.innerHTML = `
        <div class="source-head">
          <div class="source-id-group">
            <span class="source-num">[${src.id}]</span>
            <span class="source-title" title="${escapeHtml(src.source)}">${escapeHtml(src.source)}</span>
          </div>
          <span class="source-page">${escapeHtml(pageLabel)}</span>
        </div>
        <div class="source-relevance">
          <div class="rel-track"><div class="rel-fill" style="width:${src.relevance}%"></div></div>
          <span class="rel-score">${src.relevance}% · d=${src.distance}</span>
        </div>
        <p class="source-snippet">${escapeHtml(src.snippet)}</p>
      `;
      el.sourceList.appendChild(card);
    }
  }

  // Each answer keeps its own sources, so older citations still open the right passage.
  const messageSources = new WeakMap();

  function showMessageSources(node) {
    const sources = messageSources.get(node);
    if (sources && sources !== state.currentSources) renderSources(sources);
  }

  function highlightSource(id) {
    openInspector();
    switchTab("sources");
    const cards = el.sourceList.querySelectorAll(".source-card");
    cards.forEach((c) => c.classList.remove("highlighted"));
    const target = el.sourceList.querySelector(`.source-card[data-source-id="${id}"]`);
    if (target) {
      target.classList.add("highlighted");
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      setTimeout(() => target.classList.remove("highlighted"), 2600);
    }
  }

  function updateTelemetry({ retrievalMs, generationMs, totalMs }) {
    if (retrievalMs !== undefined) {
      el.metricRetrieval.textContent = formatMs(retrievalMs);
    }
    if (generationMs !== undefined) {
      el.metricGeneration.textContent = formatMs(generationMs);
    }
    if (totalMs !== undefined) {
      el.metricTotal.textContent = formatMs(totalMs);
      el.topLatencyPill.textContent = `${formatMs(totalMs)} · ${state.currentSources.length} refs`;
      el.topLatencyPill.hidden = false;
    }
    const r = retrievalMs || 0;
    const g = generationMs || 0;
    const sum = r + g;
    if (sum > 0) {
      el.segRetrieval.style.width = `${Math.max(4, (r / sum) * 100)}%`;
      el.segGeneration.style.width = `${Math.max(4, (g / sum) * 100)}%`;
    }
  }

  async function fetchStatus() {
    try {
      const res = await fetch("/api/status", { headers: sessionHeaders });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      state.engines = data.engines || {};
      state.models = data.models || [];
      state.embeddingModel = data.embedding_model;
      el.embeddingModelTag.textContent = (data.embedding_model || "").split("/").pop() || "all-MiniLM-L6-v2";

      el.apiStatusDot.classList.add("ok");
      el.apiStatusDot.classList.remove("warn");
      el.apiStatusDot.title = "Backend connected";

      if (data.groq_key_configured) {
        el.keyIndicator.textContent = "Groq ready";
        el.keyIndicator.classList.remove("missing");
      } else {
        el.keyIndicator.textContent = "Missing API key";
        el.keyIndicator.classList.add("missing");
        toast("GROQ_API_KEY is not configured in .env", "err", 6000);
      }

      if (el.modelSelect.options.length === 0 && state.models.length > 0) {
        for (const m of state.models) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.label;
          el.modelSelect.appendChild(opt);
        }
        state.selectedModel = data.default_model || state.models[0].id;
        el.modelSelect.value = state.selectedModel;
      }

      renderStatus();
    } catch (err) {
      el.apiStatusDot.classList.add("warn");
      el.apiStatusDot.title = "Backend unreachable";
      toast(`Could not reach backend: ${err.message}`, "err", 5000);
    }
  }

  /* --------------------------------------------------------------------------
     Auto-Indexing PDF Upload
     -------------------------------------------------------------------------- */

  async function handlePdfUpload(fileList) {
    if (!fileList || fileList.length === 0 || state.isUploading) return;

    const files = Array.from(fileList);
    const nonPdf = files.find((f) => !f.name.toLowerCase().endsWith(".pdf"));
    if (nonPdf) {
      toast(`"${nonPdf.name}" is not a PDF file.`, "err");
      return;
    }

    if (state.chunkOverlap >= state.chunkSize) {
      toast("Chunk overlap must be smaller than chunk size.", "err");
      return;
    }

    state.isUploading = true;
    el.dropzone.classList.add("uploading");
    el.uploadProgress.hidden = false;
    toast(`Auto-indexing ${files.length} PDF(s) into ${engineLabel(state.engine)}...`, "info", 2800);

    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    form.append("engine", state.engine);
    form.append("replace", String(state.uploadMode === "replace"));
    form.append("chunk_size", String(state.chunkSize));
    form.append("chunk_overlap", String(state.chunkOverlap));

    try {
      const res = await fetch("/api/upload", { method: "POST", headers: sessionHeaders, body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      if (data.engines) state.engines = data.engines;
      renderStatus();
      toast(
        `Indexed ${data.added_chunks} chunks (${data.total_pages} pages) into ${engineLabel(state.engine)}.`,
        "ok",
        4500
      );
    } catch (err) {
      toast(`Upload failed: ${err.message}`, "err", 5500);
    } finally {
      state.isUploading = false;
      el.dropzone.classList.remove("uploading");
      el.uploadProgress.hidden = true;
      el.pdfFileInput.value = "";
    }
  }

  async function resetToDefault() {
    try {
      const res = await fetch("/api/reset", {
        method: "POST",
        headers: { ...sessionHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ engine: state.engine }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      if (data.engines) state.engines = data.engines;
      renderStatus();
      toast(`Reverted ${engineLabel(state.engine)} to the default saved index.`, "ok");
    } catch (err) {
      toast(`Could not reset index: ${err.message}`, "err");
    }
  }

  /* --------------------------------------------------------------------------
     Chat Rendering & NDJSON Streaming
     -------------------------------------------------------------------------- */

  function scrollToBottom() {
    el.messagesViewport.scrollTop = el.messagesViewport.scrollHeight;
  }

  function appendUserMessage(text) {
    el.emptyState.hidden = true;
    const node = document.createElement("div");
    node.className = "msg msg-user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    node.appendChild(bubble);
    el.messagesInner.appendChild(node);
    scrollToBottom();
  }

  function createAssistantPlaceholder(engineKey, modelName) {
    const node = document.createElement("div");
    node.className = "msg msg-assistant";
    node.innerHTML = `
      <div class="msg-meta">
        <span class="msg-role-badge">Assistant</span>
        <span>·</span>
        <span>${escapeHtml(engineLabel(engineKey))}</span>
        <span>·</span>
        <span class="mono-tag">${escapeHtml(modelName)}</span>
      </div>
      <div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>
      <div class="msg-actions" hidden>
        <button type="button" class="msg-action-btn copy-btn" title="Copy answer">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <rect x="9" y="9" width="13" height="13" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
          </svg>
          <span>Copy</span>
        </button>
        <button type="button" class="msg-action-btn sources-jump-btn" title="Open sources">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" />
          </svg>
          <span>View sources</span>
        </button>
      </div>
    `;
    el.messagesInner.appendChild(node);
    scrollToBottom();
    return node;
  }

  function setStreamingUI(active) {
    state.isStreaming = active;
    el.sendBtn.classList.toggle("streaming", active);
    el.sendBtn.setAttribute("aria-label", active ? "Stop generating" : "Send question");
  }

  async function submitQuestion(question) {
    const trimmed = question.trim();
    if (!trimmed) return;
    if (state.isStreaming) return;

    appendUserMessage(trimmed);
    el.questionInput.value = "";
    el.questionInput.style.height = "auto";

    const assistantNode = createAssistantPlaceholder(state.engine, state.selectedModel);
    const bubble = assistantNode.querySelector(".msg-bubble");
    const actions = assistantNode.querySelector(".msg-actions");
    const copyBtn = assistantNode.querySelector(".copy-btn");
    const jumpBtn = assistantNode.querySelector(".sources-jump-btn");

    const controller = new AbortController();
    state.abortController = controller;
    setStreamingUI(true);

    let fullText = "";
    let retrievalMs = undefined;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { ...sessionHeaders, "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          question: trimmed,
          engine: state.engine,
          model: state.selectedModel,
          top_k: state.topK,
          temperature: state.temperature,
        }),
      });

      if (!res.ok || !res.body) {
        let msg = `HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          msg = errJson.detail || msg;
        } catch { /* ignore */ }
        throw new Error(msg);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.trim()) continue;
          const evt = JSON.parse(line);
          if (evt.type === "sources") {
            retrievalMs = evt.retrieval_ms;
            renderSources(evt.sources);
            messageSources.set(assistantNode, state.currentSources);
            if (evt.engine_status) {
              state.engines[evt.engine] = evt.engine_status;
              renderStatus();
            }
            updateTelemetry({ retrievalMs });
          } else if (evt.type === "token") {
            fullText += evt.content;
            bubble.innerHTML = renderMarkdown(fullText);
            scrollToBottom();
          } else if (evt.type === "done") {
            updateTelemetry({
              retrievalMs: evt.retrieval_ms ?? retrievalMs,
              generationMs: evt.generation_ms,
              totalMs: evt.total_ms,
            });
          } else if (evt.type === "error") {
            throw new Error(evt.message || "Streaming error");
          }
        }
      }

      if (!fullText) {
        fullText = "I don't know based on the loaded document(s).";
        bubble.innerHTML = renderMarkdown(fullText);
      }

      actions.hidden = false;
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(fullText);
          copyBtn.querySelector("span").textContent = "Copied";
          setTimeout(() => { copyBtn.querySelector("span").textContent = "Copy"; }, 1400);
        } catch {
          toast("Unable to copy to clipboard.", "err");
        }
      });
      jumpBtn.addEventListener("click", () => {
        showMessageSources(assistantNode);
        openInspector();
        switchTab("sources");
      });
    } catch (err) {
      if (err.name === "AbortError") {
        if (!fullText) {
          bubble.innerHTML = `<p><em>Generation stopped.</em></p>`;
        }
      } else {
        assistantNode.classList.add("error");
        bubble.textContent = `Error: ${err.message}`;
        toast(err.message, "err", 5000);
      }
    } finally {
      state.abortController = null;
      setStreamingUI(false);
      scrollToBottom();
    }
  }

  function clearConversation() {
    if (state.abortController) state.abortController.abort();
    const msgs = el.messagesInner.querySelectorAll(".msg");
    msgs.forEach((m) => m.remove());
    el.emptyState.hidden = false;
    el.topLatencyPill.hidden = true;
    renderSources([]);
  }

  /* --------------------------------------------------------------------------
     Event Wiring
     -------------------------------------------------------------------------- */

  function bindEvents() {
    el.themeToggleBtn.addEventListener("click", toggleTheme);
    el.toggleRightBtn.addEventListener("click", toggleInspector);
    el.closeRightBtn.addEventListener("click", () => {
      if (isDrawerViewport()) {
        el.shell.classList.remove("mobile-right-open");
      } else {
        el.shell.classList.add("right-collapsed");
      }
    });
    el.openLeftBtn.addEventListener("click", () => el.shell.classList.add("mobile-left-open"));
    el.closeLeftBtn.addEventListener("click", () => el.shell.classList.remove("mobile-left-open"));
    el.backdrop.addEventListener("click", closeDrawers);

    el.clearChatBtn.addEventListener("click", clearConversation);
    el.resetDefaultBtn.addEventListener("click", resetToDefault);

    // Engine switching
    el.engineCards().forEach((card) => {
      card.addEventListener("click", () => {
        state.engine = card.dataset.engine;
        renderStatus();
        toast(`Switched active engine to ${engineLabel(state.engine)}.`, "info", 2200);
      });
    });

    // Replace vs Append
    el.segBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        state.uploadMode = btn.dataset.mode;
        el.segBtns().forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    // Dropzone & inline upload button
    el.dropzone.addEventListener("click", () => el.pdfFileInput.click());
    el.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        el.pdfFileInput.click();
      }
    });
    el.inlineUploadBtn.addEventListener("click", () => el.pdfFileInput.click());
    el.pdfFileInput.addEventListener("change", (e) => handlePdfUpload(e.target.files));

    ["dragenter", "dragover"].forEach((evtName) => {
      el.dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        el.dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evtName) => {
      el.dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        el.dropzone.classList.remove("dragover");
      });
    });
    el.dropzone.addEventListener("drop", (e) => handlePdfUpload(e.dataTransfer.files));

    // Tabs
    el.tabBtns().forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Settings
    el.modelSelect.addEventListener("change", (e) => {
      state.selectedModel = e.target.value;
      renderStatus();
    });
    el.topKSlider.addEventListener("input", (e) => {
      state.topK = Number(e.target.value);
      el.topKVal.textContent = String(state.topK);
      renderSpecs();
    });
    el.tempSlider.addEventListener("input", (e) => {
      state.temperature = Number(e.target.value);
      el.tempVal.textContent = state.temperature.toFixed(2);
      renderSpecs();
    });
    el.chunkSizeSlider.addEventListener("input", (e) => {
      state.chunkSize = Number(e.target.value);
      el.chunkSizeVal.textContent = String(state.chunkSize);
      renderSpecs();
    });
    el.chunkOverlapSlider.addEventListener("input", (e) => {
      state.chunkOverlap = Number(e.target.value);
      el.chunkOverlapVal.textContent = String(state.chunkOverlap);
      renderSpecs();
    });

    // Composer auto-resize & submit/stop
    el.questionInput.addEventListener("input", () => {
      el.questionInput.style.height = "auto";
      el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 160)}px`;
    });
    el.questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!state.isStreaming) submitQuestion(el.questionInput.value);
      }
    });
    el.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      if (state.isStreaming && state.abortController) {
        state.abortController.abort();
      } else {
        submitQuestion(el.questionInput.value);
      }
    });

    // Clickable [n] citations delegated on messages container
    el.messagesInner.addEventListener("click", (e) => {
      const pill = e.target.closest(".cite-pill");
      if (pill && pill.dataset.cite) {
        showMessageSources(pill.closest(".msg"));
        highlightSource(Number(pill.dataset.cite));
      }
    });
  }

  initTheme();
  bindEvents();
  fetchStatus();
})();
