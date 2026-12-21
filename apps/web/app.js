/* Aethroxis Brain - chat front end (no dependencies) */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const messagesEl = $("messages");
  const inputEl = $("input");
  const sendBtn = $("send");
  const domainsEl = $("domains");
  const convEl = $("conversations");

  const state = {
    conversationId: null,
    domain: null,          // null => auto
    sending: false,
  };

  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /* ---------- tiny safe markdown renderer ---------- */
  function renderMarkdown(text) {
    const blocks = [];
    let t = esc(text || "");
    t = t.replace(/```(\w+)?\n([\s\S]*?)```/g, (_, lang, code) => {
      blocks.push(`<pre><code>${code.replace(/\n$/, "")}</code></pre>`);
      return `\u0000CODE${blocks.length - 1}\u0000`;
    });
    t = t.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    t = t.replace(/^### (.*)$/gm, "<strong>$1</strong>");
    t = t.replace(/^## (.*)$/gm, "<strong>$1</strong>");
    t = t.replace(/^# (.*)$/gm, "<strong>$1</strong>");
    t = t.replace(/^[-*] (.*)$/gm, "• $1");
    t = t.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => blocks[Number(i)]);
    return t;
  }

  /* ---------- API helpers ---------- */
  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); } catch { data = { detail: text }; }
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  /* ---------- rendering ---------- */
  function hideWelcome() {
    const w = messagesEl.querySelector(".welcome");
    if (w) w.remove();
  }

  function addMessage(role, content, extra = {}) {
    hideWelcome();
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    wrap.innerHTML = `
      <div class="avatar">${role === "user" ? "You" : "A"}</div>
      <div class="bubble">
        <div class="role">${role === "user" ? "You" : "Aethroxis Brain"}</div>
        <div class="content"></div>
        <div class="meta"></div>
      </div>`;
    const contentEl = wrap.querySelector(".content");
    if (role === "user") {
      contentEl.textContent = content;
    } else {
      contentEl.innerHTML = renderMarkdown(content);
    }
    messagesEl.appendChild(wrap);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    if (extra.error) {
      wrap.querySelector(".meta").innerHTML = `<div class="error-box">${esc(extra.error)}</div>`;
    }
    return wrap;
  }

  function attachMeta(wrap, data) {
    const meta = wrap.querySelector(".meta");
    meta.innerHTML = "";
    const cits = data.citations || [];
    if (cits.length) {
      const det = document.createElement("details");
      det.className = "citations";
      det.open = false;
      const items = cits
        .map((c, i) => `<li><b>[S${i + 1}]</b> ${esc(c.source)} <em>(${esc(c.domain)}, score ${c.score})</em><br>${esc(c.preview || "")}</li>`)
        .join("");
      det.innerHTML = `<summary>${cits.length} source${cits.length > 1 ? "s" : ""} used</summary><ul>${items}</ul>`;
      meta.appendChild(det);
    }
    if (data.reasoning) {
      const r = document.createElement("div");
      r.className = "reasoning";
      r.textContent = data.reasoning;
      meta.appendChild(r);
    }
  }

  function setBadges(data) {
    const retrieval = $("retrieval-badge");
    if (data && data.retrieval_performed) {
      retrieval.classList.remove("hidden");
      retrieval.classList.add("on");
      retrieval.textContent = `grounded · ${data.domain}`;
    } else {
      retrieval.classList.add("hidden");
    }
    if (data && data.domain) $("domain-label").textContent = data.domain;
  }

  /* ---------- streaming chat ---------- */
  async function send(question) {
    if (state.sending || !question.trim()) return;
    state.sending = true;
    sendBtn.disabled = true;
    addMessage("user", question);

    const wrap = addMessage("assistant", "");
    const contentEl = wrap.querySelector(".content");
    contentEl.classList.add("typing");

    let answer = "";
    let finalData = null;

    try {
      const res = await fetch("/api/v1/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: question,
          domain: state.domain,
          conversation_id: state.conversationId,
        }),
      });
      if (!res.ok || !res.body) {
        const err = await res.text();
        throw new Error(err || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";
        for (const part of parts) {
          const line = part.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          let ev;
          try { ev = JSON.parse(line.slice(6)); } catch { continue; }
          if (ev.type === "meta") {
            state.conversationId = ev.conversation_id;
            setBadges(ev);
          } else if (ev.type === "token") {
            answer += ev.text || "";
            contentEl.innerHTML = renderMarkdown(answer);
            messagesEl.scrollTop = messagesEl.scrollHeight;
          } else if (ev.type === "done") {
            finalData = ev;
            answer = ev.answer || answer;
            state.conversationId = ev.conversation_id || state.conversationId;
            contentEl.innerHTML = renderMarkdown(answer);
            attachMeta(wrap, ev);
          } else if (ev.type === "error") {
            throw new Error(ev.detail || "stream failed");
          }
        }
      }
      contentEl.classList.remove("typing");
      if (!finalData) attachMeta(wrap, {});
      loadConversations();
    } catch (err) {
      contentEl.classList.remove("typing");
      wrap.querySelector(".meta").innerHTML =
        `<div class="error-box">${esc(err.message)}</div>`;
    } finally {
      state.sending = false;
      sendBtn.disabled = false;
      inputEl.focus();
    }
  }

  /* ---------- domains ---------- */
  async function loadDomains() {
    try {
      const data = await api("/api/v1/knowledge/domains");
      domainsEl.innerHTML = "";
      const auto = document.createElement("div");
      auto.className = "domain" + (state.domain === null ? " active" : "");
      auto.innerHTML = `<span>auto-detect</span><small>all domains</small>`;
      auto.onclick = () => { state.domain = null; renderDomainSelection(); };
      domainsEl.appendChild(auto);

      for (const d of data.domains) {
        const el = document.createElement("div");
        el.className = "domain" + (state.domain === d.name ? " active" : "");
        el.dataset.name = d.name;
        el.innerHTML = `<span>${esc(d.name)}</span><small>${d.documents} docs · ${d.chunks} chunks</small>`;
        el.onclick = () => { state.domain = d.name; renderDomainSelection(); };
        domainsEl.appendChild(el);
      }
    } catch (e) {
      domainsEl.innerHTML = `<p class="status">${esc(e.message)}</p>`;
    }
  }

  function renderDomainSelection() {
    domainsEl.querySelectorAll(".domain").forEach((el) => {
      el.classList.toggle("active", (el.dataset.name || null) === state.domain);
    });
    $("domain-label").textContent = state.domain || "general";
  }

  /* ---------- conversations ---------- */
  async function loadConversations() {
    try {
      const data = await api("/api/v1/conversations");
      convEl.innerHTML = "";
      for (const c of data.conversations) {
        const li = document.createElement("li");
        li.textContent = c.title || "New chat";
        li.title = c.title || "";
        if (c.id === state.conversationId) li.classList.add("active");
        li.onclick = () => openConversation(c.id);
        convEl.appendChild(li);
      }
    } catch { /* sidebar list is best-effort */ }
  }

  async function openConversation(id) {
    try {
      const data = await api(`/api/v1/conversations/${encodeURIComponent(id)}`);
      state.conversationId = id;
      messagesEl.innerHTML = "";
      for (const m of data.messages) {
        const w = addMessage(m.role, m.content);
        if (m.role === "assistant") attachMeta(w, { citations: m.citations || [] });
      }
      loadConversations();
    } catch (e) {
      alert(e.message);
    }
  }

  /* ---------- health ---------- */
  async function loadHealth() {
    const dot = $("health-dot");
    const text = $("health-text");
    try {
      const h = await api("/api/v1/health");
      const ok = h.status === "healthy";
      dot.className = "dot " + (ok ? "ok" : "warn");
      text.textContent = ok ? "model online" : "model offline";
      $("embedder-badge").textContent = `embedder: ${h.embedder?.active || "?"}`;
      const active = (h.model?.backends && Object.entries(h.model.backends).find(([, v]) => v.healthy)) || null;
      $("model-label").textContent = active ? `${active[0]} · ${active[1].model}` : "no backend";
    } catch {
      dot.className = "dot";
      text.textContent = "API unreachable";
    }
  }

  /* ---------- events ---------- */
  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = inputEl.value.trim();
    if (!q) return;
    inputEl.value = "";
    inputEl.style.height = "auto";
    send(q);
  });

  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("composer").requestSubmit();
    }
  });

  inputEl.addEventListener("input", () => {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 200) + "px";
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => send(chip.dataset.q));
  });

  $("new-chat").addEventListener("click", () => {
    state.conversationId = null;
    messagesEl.innerHTML = `
      <div class="welcome">
        <h2>Ask your own data.</h2>
        <p>Answers are grounded in your private domains and cite the exact source.</p>
      </div>`;
    loadConversations();
  });

  $("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = $("upload-status");
    const file = $("upload-file").files[0];
    if (!file) { status.textContent = "choose a file first"; return; }
    const fd = new FormData();
    fd.append("domain", $("upload-domain").value);
    fd.append("file", file);
    status.textContent = "uploading and indexing…";
    try {
      const r = await api("/api/v1/knowledge/upload", { method: "POST", body: fd });
      status.textContent = `${r.status}: ${r.source} (${r.chunks ?? 0} chunks)`;
      $("upload-file").value = "";
      loadDomains();
    } catch (err) {
      status.textContent = err.message;
    }
  });

  /* ---------- boot ---------- */
  loadDomains();
  loadConversations();
  loadHealth();
  setInterval(loadHealth, 15000);
})();
