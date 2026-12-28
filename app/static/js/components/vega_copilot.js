/* Global Vega AI Copilot Drawer: full-site context-aware offline assistant & one-click alert diagnosis. */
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
    // Delegate seamlessly to the top portal's unified drawer so conversation stays persistent across tabs.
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
    get_dual_forecast_status: ["读取双剩余时间预测", "Dual forecast status"],
    get_system_health_and_diagnostics: ["检查采集与系统健康", "System health check"],
    draft_inspection_checklist: ["匹配 FMEA 排查清单", "FMEA checklist draft"],
    search_knowledge_base: ["检索离线工艺知识库", "Offline KB search"],
    get_alarm_and_shadow_summary: ["查询报警与 Shadow 台账", "Alarm & Shadow ledger"],
    get_live_status: ["读取现场实时状态", "Live status"],
    get_day_summary: ["汇总单日运行概况", "Day summary"],
    get_parameter_trend: ["查询参数变化趋势", "Parameter trend"],
    get_parameter_statistics: ["计算参数统计量", "Parameter stats"],
    find_threshold_events: ["检索阈值越界片段", "Threshold events"],
    get_data_quality: ["核查数据质量与断档", "Data quality check"],
    get_data_coverage: ["查看历史数据覆盖", "Data coverage"],
  };

  let statusInfo = { connected: false, models: [], fast_model: null, deep_model: null, model_profiles: [] };
  let messages = [];
  let busy = false;
  let controller = null;
  let activeContext = {};

  const backdrop = document.createElement("div");
  backdrop.className = "vega-drawer-backdrop";
  const drawer = document.createElement("aside");
  drawer.id = "vegaCopilotDrawer";
  drawer.className = "vega-drawer";
  drawer.setAttribute("role", "dialog");
  drawer.setAttribute("aria-label", "Vega AI Copilot");
  drawer.innerHTML = `
    <header class="vega-drawer-head">
      <div class="vega-drawer-brand">
        <img src="/static/img/vega.svg" alt="" />
        <div>
          <h2>Vega Copilot</h2>
          <div class="vega-drawer-status" id="vegaStatus" data-state="offline"><i></i><span>${esc(say("检查本地模型…", "Checking local LLM…"))}</span></div>
        </div>
      </div>
      <div class="vega-drawer-head-actions">
        <button type="button" class="vega-icon-btn" id="vegaClearBtn" title="${esc(say("清空会话", "Clear"))}">
          <svg viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>
        </button>
        <button type="button" class="vega-icon-btn" id="vegaFullBtn" title="${esc(say("在完整 AI 对话页打开", "Open full AI chat"))}">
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
      <textarea id="vegaInput" rows="2" maxlength="4000" placeholder="${esc(say("问当前预警、参数波动、FMEA 排查或历史数据…", "Ask about alerts, trends, FMEA checks, or historical data…"))}"></textarea>
      <div class="vega-composer-bar">
        <div class="vega-composer-left">
          <select id="vegaModelSelect" class="vega-model-select" aria-label="Local model"></select>
          <label class="vega-think-label"><input type="checkbox" id="vegaThinkToggle" /><span>${esc(say("深度思考", "Deep think"))}</span></label>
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

  function renderMarkdown(text) {
    const safe = esc(text || "");
    const withCites = safe
      .replace(/\[E(\d+)\]/g, '<span class="vega-cite">E$1</span>')
      .replace(/\[KB(\d+)\]/g, '<span class="vega-cite vega-cite--kb">KB$1</span>')
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    const lines = withCites.split(/\r?\n/);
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
    const chips = [
      { id: "diag", alert: true, label: say("⚡ 诊断当前预警", "⚡ Diagnose alert"), action: () => runDiagnose({ channel: activeContext.channel || "auto" }) },
      { id: "brief", label: say("📋 生成班次检查单", "📋 Inspection checklist"), prompt: say("结合当前双剩余时间状态和离线 FMEA 知识库，生成一份简洁的现场检查清单。", "Draft a concise on-site inspection checklist from current dual forecasts and FMEA KB.") },
      { id: "health", label: say("🩺 数据与系统健康", "🩺 System health"), prompt: say("检查当前采集连接、历史数据中心状态、存储容量以及模型运行器是否有超时或错误。", "Check collector status, data index storage, and model runner health/timeouts.") },
      { id: "shadow", label: say("📊 报警与 Shadow 台账", "📊 Shadow ledger"), prompt: say("汇总最近的 Shadow 人工反馈（采纳/延后/忽略）和审计记录。", "Summarize recent Shadow operator feedback and audit records.") },
    ];
    if (activeContext.data_view?.start && activeContext.data_view?.end) {
      chips.unshift({
        id: "range",
        alert: false,
        label: say("📈 解读当前选中时段", "📈 Analyze selected range"),
        prompt: say(
          `分析数据中心当前选中的时段（${activeContext.data_view.start} 至 ${activeContext.data_view.end}）关键参数变化和越界情况，并给出 FMEA 核查建议。`,
          `Analyze parameter trends and exceedances in the selected range (${activeContext.data_view.start} to ${activeContext.data_view.end}) with FMEA checks.`
        ),
      });
    }
    const host = $("vegaQuickChips");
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
      txt.textContent = say(
        `数据中心上下文：${activeContext.data_view.start.slice(5, 16)} ~ ${activeContext.data_view.end.slice(5, 16)}`,
        `Data range: ${activeContext.data_view.start.slice(5, 16)} ~ ${activeContext.data_view.end.slice(5, 16)}`
      );
    } else {
      pill.hidden = true;
    }
  }

  function renderMessages() {
    const box = $("vegaMessages");
    if (!messages.length) {
      box.innerHTML = `<div class="vega-empty"><strong>${esc(say("Vega 离线工业智能助手", "Vega Offline Industrial Copilot"))}</strong>${esc(
        say(
          "100% 本地运行 · 所有数字经工具实时核验 [E#]，排查步骤对照离线 SOP/FMEA [KB#]。点上方快捷按钮或直接提问。",
          "100% local offline · Figures verified via tools [E#], checklists grounded in SOP/FMEA [KB#]. Pick a chip above or ask below."
        )
      )}</div>`;
      return;
    }
    box.replaceChildren(
      ...messages.map((m, idx) => {
        const wrap = document.createElement("div");
        wrap.className = `vega-msg vega-msg--${m.role}`;
        if (m.tools?.length) {
          const tRow = document.createElement("div");
          tRow.className = "vega-tools";
          m.tools.forEach((t) => {
            const tag = document.createElement("span");
            tag.className = "vega-tool-tag";
            const pair = TOOL_LABELS[t.name];
            const label = pair ? say(pair[0], pair[1]) : t.name;
            tag.textContent = `${label}${t.seconds != null ? ` · ${t.seconds}s` : ""}`;
            tRow.appendChild(tag);
          });
          wrap.appendChild(tRow);
        }
        if (m.thinking) {
          const det = document.createElement("details");
          det.className = "vega-thinking";
          det.innerHTML = `<summary>${esc(say("查看推理过程", "View reasoning"))}</summary><pre>${esc(m.thinking)}</pre>`;
          wrap.appendChild(det);
        }
        const bubble = document.createElement("div");
        bubble.className = "vega-bubble";
        bubble.innerHTML = m.role === "user" ? esc(m.text) : renderMarkdown(m.text || (m.streaming ? say("正在分析…", "Analyzing…") : ""));
        wrap.appendChild(bubble);
        if (m.role === "assistant" && !m.streaming && m.text) {
          const actions = document.createElement("div");
          actions.className = "vega-msg-actions";
          if (m.meta) {
            const meta = document.createElement("span");
            meta.textContent = m.meta;
            actions.appendChild(meta);
          }
          const copyBtn = document.createElement("button");
          copyBtn.type = "button";
          copyBtn.className = "vega-mini-btn";
          copyBtn.textContent = say("复制内容", "Copy");
          copyBtn.onclick = () => {
            navigator.clipboard?.writeText(m.text).then(() => {
              copyBtn.textContent = say("已复制 ✓", "Copied ✓");
              setTimeout(() => (copyBtn.textContent = say("复制内容", "Copy")), 1600);
            });
          };
          const shadowBtn = document.createElement("button");
          shadowBtn.type = "button";
          shadowBtn.className = "vega-mini-btn";
          shadowBtn.textContent = say("记入 Shadow 采纳", "Log Shadow accept");
          shadowBtn.onclick = async () => {
            try {
              const r = await fetch("/api/audit/shadow", {
                method: "POST",
                headers: { "Content-Type": "application/json", "X-Phase2-Request": "1" },
                body: JSON.stringify({
                  channel: activeContext.channel || "both",
                  decision: "accepted",
                  note: `[Vega AI] ${m.text.slice(0, 180)}`,
                }),
              });
              shadowBtn.textContent = r.ok ? say("已入账 ✓", "Logged ✓") : say("记录失败", "Failed");
            } catch {
              shadowBtn.textContent = say("记录失败", "Failed");
            }
          };
          actions.append(copyBtn, shadowBtn);
          wrap.appendChild(actions);
        }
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
      const deep = statusInfo.deep_model || fast;
      st.querySelector("span").textContent =
        fast !== deep
          ? say(`本地离线 · 快 ${fast} / 深 ${deep}`, `Offline · Fast ${fast} / Deep ${deep}`)
          : say(`本地离线模型 · ${fast}`, `Local offline · ${fast}`);
      const prev = sel.value;
      sel.innerHTML =
        `<option value="auto">${esc(say("智能路由（快/深自动）", "Auto router (Fast/Deep)"))}</option>` +
        statusInfo.models
          .map((m) => {
            const prof = (statusInfo.model_profiles || []).find((p) => p.name === m);
            const tag = prof?.parameter_size ? ` (${prof.parameter_size}${prof.quantization ? " " + prof.quantization : ""})` : "";
            return `<option value="${esc(m)}">${esc(m + tag)}</option>`;
          })
          .join("");
      if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
      else sel.value = "auto";
    } else {
      st.dataset.state = "offline";
      st.querySelector("span").textContent = say("离线规则模式（本地 Ollama 未连）", "Offline rules (Ollama not connected)");
      sel.innerHTML = `<option value="offline">${esc(say("离线规则排查", "Offline rules"))}</option>`;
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
        assistantMsg.text = err.detail || say("本地模型未连接，可先点「⚡ 诊断当前预警」查看离线排查清单。", "Local LLM unavailable; click Diagnose Alert for offline checklist.");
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
          } else if (ev.type === "thinking") {
            assistantMsg.thinking = (assistantMsg.thinking || "") + (ev.text || "");
          } else if (ev.type === "retract" || ev.type === "revise") {
            assistantMsg.text = "";
          } else if (ev.type === "token") {
            assistantMsg.text += ev.text || "";
          } else if (ev.type === "error") {
            assistantMsg.text = ev.message || say("生成中断。", "Interrupted.");
          } else if (ev.type === "done") {
            const parts = [];
            if (ev.model) parts.push(ev.model);
            if (ev.seconds != null) parts.push(`${ev.seconds}s`);
            if (ev.tokens_per_second) parts.push(`${ev.tokens_per_second} tok/s`);
            assistantMsg.meta = parts.join(" · ");
          }
          renderMessages();
        }
      }
    } catch (err) {
      if (err?.name !== "AbortError") {
        assistantMsg.text = say("请求失败，请检查服务连接。", "Request failed.");
      }
    } finally {
      assistantMsg.streaming = false;
      setBusy(false);
      controller = null;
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
    const title = ch === "voltage" ? say("诊断电极剩余带电时间预警", "Diagnose electrode life alert")
      : ch === "feed" ? say("诊断送粉速率异常预警", "Diagnose feed anomaly alert")
      : say("一键诊断当前设备预警与运行健康", "Diagnose current alerts & system health");
    messages.push({ role: "user", text: title });
    const assistantMsg = { role: "assistant", text: "", thinking: "", tools: [], streaming: true, meta: "" };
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
    const assistantMsg = { role: "assistant", text: "", thinking: "", tools: [], streaming: true, meta: "" };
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
