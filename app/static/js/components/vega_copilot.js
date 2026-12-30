/* Global Vega slide-over drawer: concise, context-aware offline assistant. */
(() => {
  "use strict";
  if (typeof document === "undefined") return;
  const isChildPortal = (() => {
    try {
      return window !== window.top && Boolean(window.top?.P2VegaCopilot);
    } catch {
      return false;
    }
  })();

  if (isChildPortal) {
    window.P2VegaCopilot = {
      open: (opts = {}) => window.top.P2VegaCopilot.open(opts),
      diagnose: (opts = {}) => window.top.P2VegaCopilot.diagnose(opts),
      close: () => window.top.P2VegaCopilot.close(),
    };
    return;
  }

  const say = (zh, en) => (document.documentElement.lang?.startsWith("en") ? en : zh);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const TOOL_LABELS = {
    get_dual_forecast_status: ["双预测状态", "Forecast"],
    get_system_health_and_diagnostics: ["系统健康", "Health"],
    draft_inspection_checklist: ["排查清单", "Checklist"],
    search_knowledge_base: ["工艺知识库", "KB"],
    get_alarm_and_shadow_summary: ["反馈记录", "Records"],
    get_live_status: ["实时状态", "Live"],
    get_day_summary: ["单日概况", "Day summary"],
    get_parameter_trend: ["参数趋势", "Trend"],
    get_parameter_statistics: ["参数统计", "Stats"],
    find_threshold_events: ["越界记录", "Events"],
    get_data_quality: ["数据质量", "Quality"],
    get_data_coverage: ["数据覆盖", "Coverage"],
  };

  const DRAWER_KEY = "phase2VegaDrawer_v1";
  function loadDrawerMessages() {
    try {
      const raw = JSON.parse(localStorage.getItem(DRAWER_KEY) || "[]");
      if (!Array.isArray(raw)) return [];
      return raw
        .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.text === "string" && m.text.trim())
        .slice(-20)
        .map((m) => ({ role: m.role, text: m.text, visuals: Array.isArray(m.visuals) ? m.visuals : [], tools: [], streaming: false }));
    } catch {
      return [];
    }
  }
  function saveDrawerMessages() {
    try {
      const clean = messages
        .filter((m) => !m.streaming && m.text && m.text.trim())
        .slice(-20)
        .map((m) => ({ role: m.role, text: m.text, visuals: m.visuals || [] }));
      localStorage.setItem(DRAWER_KEY, JSON.stringify(clean));
    } catch {}
  }

  let statusInfo = { connected: false, models: [], fast_model: null, deep_model: null, model_profiles: [] };
  let messages = loadDrawerMessages();
  let busy = false;
  let controller = null;
  let activeContext = {};

  const backdrop = document.createElement("div");
  backdrop.className = "vega-drawer-backdrop";
  const drawer = document.createElement("aside");
  drawer.id = "vegaCopilotDrawer";
  drawer.className = "vega-drawer";
  drawer.setAttribute("role", "dialog");
  drawer.setAttribute("aria-label", "Vega");
  drawer.innerHTML = `
    <header class="vega-drawer-head">
      <div class="vega-drawer-brand">
        <img src="/static/img/vega.svg" alt="" />
        <div>
          <h2>Vega</h2>
          <div class="vega-drawer-status" id="vegaStatus" data-state="offline"><i></i><span>…</span></div>
        </div>
      </div>
      <div class="vega-drawer-head-actions">
        <button type="button" class="vega-icon-btn" id="vegaClearBtn" title="${esc(say("清空", "Clear"))}">
          <svg viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>
        </button>
        <button type="button" class="vega-icon-btn" id="vegaFullBtn" title="${esc(say("完整对话", "Full chat"))}">
          <svg viewBox="0 0 24 24"><path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"/></svg>
        </button>
        <button type="button" class="vega-icon-btn" id="vegaCloseBtn" aria-label="${esc(say("关闭", "Close"))}">
          <svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg>
        </button>
      </div>
    </header>
    <div class="vega-context-pill" id="vegaContextPill" hidden>
      <span id="vegaContextText"></span>
    </div>
    <div class="vega-quick-chips" id="vegaQuickChips"></div>
    <div class="vega-messages" id="vegaMessages" aria-live="polite"></div>
    <form class="vega-composer" id="vegaForm">
      <textarea id="vegaInput" rows="2" maxlength="4000" placeholder="${esc(say("问 Vega…", "Ask Vega…"))}"></textarea>
      <div class="vega-composer-bar">
        <div class="vega-composer-left">
          <select id="vegaModelSelect" class="vega-model-select" aria-label="Model"></select>
          <label class="vega-think-label"><input type="checkbox" id="vegaThinkToggle" /><span>${esc(say("深度思考", "Think"))}</span></label>
        </div>
        <div>
          <button type="button" class="vega-stop-btn" id="vegaStopBtn" hidden>${esc(say("停止", "Stop"))}</button>
          <button type="submit" class="vega-send-btn" id="vegaSendBtn">${esc(say("发送", "Send"))}</button>
        </div>
      </div>
    </form>
  `;
  document.body.append(backdrop, drawer);

  const $ = (id) => drawer.querySelector("#" + id);

  function stripRefs(text) {
    return String(text || "")
      .replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, "")
      .replace(/[ \t]*\[(?:E|KB)\d+(?:\s*[,，、]\s*(?:E|KB)?\d+)*\](?!\()/gi, "");
  }

  function renderMarkdown(text) {
    const safe = esc(stripRefs(text));
    const withInline = safe
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    const lines = withInline.split(/\r?\n/);
    const out = [];
    let inList = false;
    for (const raw of lines) {
      const m = /^\s*[-*•]\s+(.*)$/.exec(raw);
      if (m) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${m[1]}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        if (raw.trim()) out.push(`<p>${raw}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  function renderChips() {
    const host = $("vegaQuickChips");
    // Hide quick chips once conversation starts to keep the drawer uncluttered
    if (messages.length > 0) {
      host.hidden = true;
      return;
    }
    host.hidden = false;
    const chips = [
      { alert: Boolean(activeContext.alert), label: say("诊断预警", "Diagnose"), action: () => runDiagnose({ channel: activeContext.channel || "auto" }) },
      { label: say("排查清单", "Checklist"), prompt: say("结合当前状态给出 3 条最优先的现场检查项。", "Give the top 3 on-site checks for the current status.") },
      { label: say("系统状态", "Health"), prompt: say("简短汇报当前采集连接、数据中心与模型状态。", "Briefly summarize collector, data center, and model status.") },
    ];
    if (activeContext.data_view?.start && activeContext.data_view?.end) {
      chips[0] = {
        alert: false,
        label: say("解读当前时段", "Analyze range"),
        prompt: say(
          `简短分析 ${activeContext.data_view.start} 至 ${activeContext.data_view.end} 的参数变化和越界。`,
          `Briefly analyze trends and exceedances from ${activeContext.data_view.start} to ${activeContext.data_view.end}.`
        ),
      };
    }
    host.replaceChildren(
      ...chips.map((c) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "vega-chip-btn" + (c.alert ? " vega-chip-btn--alert" : "");
        b.textContent = c.label;
        b.onclick = () => {
          if (busy) return;
          if (c.action) c.action();
          else sendChat(c.prompt);
        };
        return b;
      })
    );
  }

  function updateContextBanner() {
    const pill = $("vegaContextPill");
    const txt = $("vegaContextText");
    if (activeContext.summary) {
      pill.hidden = false;
      pill.dataset.alert = String(Boolean(activeContext.alert));
      txt.textContent = activeContext.summary;
    } else if (activeContext.data_view?.start && activeContext.data_view?.end) {
      pill.hidden = false;
      pill.dataset.alert = "false";
      txt.textContent = `${activeContext.data_view.start.slice(5, 16)} ~ ${activeContext.data_view.end.slice(5, 16)}`;
    } else {
      pill.hidden = true;
    }
  }

  function renderMessages() {
    renderChips();
    const box = $("vegaMessages");
    if (!messages.length) {
      box.innerHTML = `<div class="vega-empty">${esc(say("有什么可以帮你？", "How can I help?"))}</div>`;
      return;
    }
    const copySvg = '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="7" y="7" width="9" height="9" rx="2"/><path d="M13 7V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2"/></svg>';
    const shimmerHtml = '<div class="vega-shimmer"><span style="width:84%"></span><span style="width:94%"></span><span style="width:56%"></span></div>';
    box.replaceChildren(
      ...messages.map((m) => {
        const wrap = document.createElement("div");
        wrap.className = `vega-msg vega-msg--${m.role}${m.streaming ? " is-streaming" : ""}`;
        if (m.role === "user") {
          const bubble = document.createElement("div");
          bubble.className = "vega-bubble";
          bubble.textContent = m.text;
          wrap.appendChild(bubble);
          return wrap;
        }
        const avatar = document.createElement("span");
        avatar.className = "vega-spark-avatar";
        avatar.innerHTML = '<img src="/static/img/vega.svg" alt="" />';
        const col = document.createElement("div");
        col.className = "vega-msg-col";
        const bubble = document.createElement("div");
        bubble.className = "vega-bubble";
        bubble.innerHTML = m.text ? renderMarkdown(m.text) : m.streaming ? shimmerHtml : "";
        col.appendChild(bubble);
        if (!m.streaming && m.visuals?.length && window.P2VegaVisuals) {
          const visHtml = window.P2VegaVisuals.renderHtml(m.visuals);
          if (visHtml) {
            const visWrap = document.createElement("div");
            visWrap.innerHTML = visHtml;
            window.P2VegaVisuals.bindLinks(visWrap, m.visuals);
            col.appendChild(visWrap.firstElementChild);
          }
        }
        if (!m.streaming && m.text) {
          const actions = document.createElement("div");
          actions.className = "vega-msg-actions";
          const copyBtn = document.createElement("button");
          copyBtn.type = "button";
          copyBtn.className = "vega-copy-icon";
          copyBtn.title = say("复制", "Copy");
          copyBtn.innerHTML = copySvg;
          copyBtn.onclick = () => {
            navigator.clipboard?.writeText(stripRefs(m.text).trim()).then(() => {
              copyBtn.classList.add("is-copied");
              setTimeout(() => copyBtn.classList.remove("is-copied"), 1200);
            });
          };
          actions.append(copyBtn);
          if (m.stats) {
            const parts = [];
            if (Number.isFinite(m.stats.tokens_per_second) && m.stats.tokens_per_second > 0) {
              parts.push(`${m.stats.tokens_per_second.toFixed(1)} tok/s`);
            }
            if (Number.isFinite(m.stats.tokens) && m.stats.tokens > 0) {
              parts.push(`${m.stats.tokens} tok`);
            }
            if (Number.isFinite(m.stats.seconds) && m.stats.seconds > 0) {
              parts.push(`${m.stats.seconds.toFixed(1)}s`);
            }
            if (parts.length) {
              const spd = document.createElement("span");
              spd.className = "vega-token-speed";
              spd.textContent = parts.join(" · ");
              actions.append(spd);
            }
          }
          col.appendChild(actions);
        } else if (m.streaming && m.text && m.firstTokenAt) {
          const live = document.createElement("div");
          live.className = "vega-msg-actions";
          const elapsed = Math.max(0.15, (performance.now() - m.firstTokenAt) / 1000);
          const est = (m.tokenEvents || 0) / elapsed;
          const spd = document.createElement("span");
          spd.className = "vega-token-speed";
          spd.textContent = est > 0.5 ? `~${est.toFixed(1)} tok/s` : say("流式输出中…", "Streaming…");
          live.append(spd);
          col.appendChild(live);
        }
        wrap.append(avatar, col);
        return wrap;
      })
    );
    box.scrollTop = box.scrollHeight;
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/api/agent/status");
      if (!res.ok) throw new Error("status");
      statusInfo = await res.json();
    } catch {
      statusInfo = { connected: false, models: [], fast_model: null, deep_model: null, model_profiles: [] };
    }
    const st = $("vegaStatus");
    const sel = $("vegaModelSelect");
    if (statusInfo.connected && statusInfo.models?.length) {
      st.dataset.state = "online";
      const fast = statusInfo.fast_model || statusInfo.default_model || statusInfo.models[0];
      st.querySelector("span").textContent = fast;
      const prev = sel.value;
      sel.innerHTML =
        `<option value="auto">${esc(say("自动", "Auto"))}</option>` +
        statusInfo.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
      if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
      else sel.value = "auto";
    } else {
      st.dataset.state = "offline";
      st.querySelector("span").textContent = say("离线", "Offline");
      sel.innerHTML = `<option value="offline">${esc(say("离线规则", "Offline"))}</option>`;
    }
  }

  function setBusy(next) {
    busy = next;
    $("vegaSendBtn").disabled = next;
    $("vegaStopBtn").hidden = !next;
  }

  async function consumeNdjson(url, payload, assistantMsg) {
    controller = new AbortController();
    setBusy(true);
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Phase2-Request": "1" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        assistantMsg.text = err.detail || say("本地模型未连接。", "Model offline.");
        assistantMsg.streaming = false;
        renderMessages();
        return;
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) continue;
          let ev;
          try { ev = JSON.parse(line); } catch { continue; }
          if (ev.type === "tool") {
            assistantMsg.tools.push(ev);
          } else if (ev.type === "visual" && ev.visual) {
            assistantMsg.visuals = assistantMsg.visuals || [];
            assistantMsg.visuals.push(ev.visual);
          } else if (ev.type === "thinking") {
            // Keep thinking internal; do not display raw reasoning trace in the drawer.
          } else if (ev.type === "retract" || ev.type === "revise") {
            assistantMsg.text = "";
            assistantMsg.tokenEvents = 0;
            assistantMsg.firstTokenAt = null;
            assistantMsg.revising = ev.type === "revise";
          } else if (ev.type === "token") {
            assistantMsg.revising = false;
            if (!assistantMsg.firstTokenAt) assistantMsg.firstTokenAt = performance.now();
            assistantMsg.tokenEvents = (assistantMsg.tokenEvents || 0) + 1;
            assistantMsg.text += ev.text || "";
          } else if (ev.type === "done") {
            assistantMsg.stats = ev;
          } else if (ev.type === "error") {
            assistantMsg.text = ev.message || say("已中断。", "Interrupted.");
          }
          renderMessages();
        }
      }
    } catch (err) {
      if (err?.name !== "AbortError") {
        assistantMsg.text = say("请求失败。", "Request failed.");
      }
    } finally {
      assistantMsg.streaming = false;
      assistantMsg.revising = false;
      setBusy(false);
      controller = null;
      saveDrawerMessages();
      renderMessages();
    }
  }

  function buildPayloadContext() {
    const ctx = { page: activeContext.page || document.documentElement.dataset.page || "portal" };
    if (activeContext.device_id) ctx.device_id = activeContext.device_id;
    if (activeContext.data_view) ctx.data_view = activeContext.data_view;
    return ctx;
  }

  async function runDiagnose(opts = {}) {
    open(opts);
    if (busy) return;
    const ch = opts.channel || activeContext.channel || "auto";
    const title = ch === "voltage" ? say("诊断电极预警", "Diagnose electrode alert")
      : ch === "feed" ? say("诊断送粉预警", "Diagnose feed alert")
      : say("诊断当前状态", "Diagnose status");
    messages.push({ role: "user", text: title });
    const assistantMsg = { role: "assistant", text: "", thinking: "", tools: [], streaming: true, revising: false };
    messages.push(assistantMsg);
    renderMessages();
    await consumeNdjson(
      "/api/agent/diagnose",
      {
        channel: ch,
        language: say("zh", "en"),
        model: $("vegaModelSelect").value === "auto" ? null : $("vegaModelSelect").value,
        think: $("vegaThinkToggle").checked,
        context: buildPayloadContext(),
      },
      assistantMsg
    );
  }

  async function sendChat(text) {
    const q = String(text || "").trim();
    if (!q || busy) return;
    if (!statusInfo.connected) {
      await runDiagnose({ channel: activeContext.channel || "auto" });
      return;
    }
    messages.push({ role: "user", text: q });
    const history = messages
      .filter((m) => m.text && !m.streaming)
      .slice(-12)
      .map((m) => ({ role: m.role, content: m.text }));
    const assistantMsg = { role: "assistant", text: "", thinking: "", tools: [], streaming: true, revising: false };
    messages.push(assistantMsg);
    renderMessages();
    await consumeNdjson(
      "/api/agent/chat",
      {
        messages: history,
        model: $("vegaModelSelect").value || "auto",
        think: $("vegaThinkToggle").checked,
        language: say("zh", "en"),
        context: buildPayloadContext(),
      },
      assistantMsg
    );
  }

  function open(opts = {}) {
    activeContext = { ...activeContext, ...opts };
    updateContextBanner();
    renderChips();
    renderMessages();
    backdrop.classList.add("open");
    drawer.classList.add("open");
    refreshStatus();
    setTimeout(() => $("vegaInput")?.focus({ preventScroll: true }), 120);
  }

  function close() {
    backdrop.classList.remove("open");
    drawer.classList.remove("open");
  }

  $("vegaCloseBtn").onclick = close;
  backdrop.onclick = close;
  $("vegaClearBtn").onclick = () => {
    if (busy) controller?.abort();
    messages = [];
    saveDrawerMessages();
    renderMessages();
  };
  $("vegaFullBtn").onclick = () => {
    close();
    if (window.HAportal?.setView) window.HAportal.setView("chat");
    else window.location.href = "/chat/";
  };
  $("vegaStopBtn").onclick = () => controller?.abort();
  $("vegaForm").onsubmit = (ev) => {
    ev.preventDefault();
    const input = $("vegaInput");
    const val = input.value.trim();
    if (!val) return;
    input.value = "";
    sendChat(val);
  };
  $("vegaInput").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      $("vegaForm").requestSubmit();
    }
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && drawer.classList.contains("open")) close();
  });

  window.P2VegaCopilot = { open, close, diagnose: runDiagnose, refreshStatus };
  refreshStatus();
})();
