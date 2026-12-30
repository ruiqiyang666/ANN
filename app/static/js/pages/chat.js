(() => {
  "use strict";
  const { $, api, guard, escape: e } = P2;
  const MODEL_KEY = "phase2ChatModel";
  const THINK_KEY = "phase2ChatThink";
  const SESSIONS_KEY = "phase2VegaSessions_v1";
  const say = (zh, en) => (window.HAi18n?.get() === "en" ? en : zh);
  let connected = false,
    companyLive = false,
    busy = false,
    models = [],
    messages = [],
    sessionId = null,
    pending = null,
    controller = null,
    paintQueued = false,
    timer = 0;

  function loadSessions() {
    try {
      const raw = JSON.parse(localStorage.getItem(SESSIONS_KEY) || "[]");
      return Array.isArray(raw) ? raw.filter((s) => s && s.id && Array.isArray(s.messages)) : [];
    } catch {
      return [];
    }
  }
  function saveCurrentSession() {
    const clean = messages
      .filter((m) => m && !m.error && typeof m.content === "string" && m.content.trim())
      .slice(-24)
      .map((m) => ({
        role: m.role,
        content: m.content,
        time: m.time || Date.now(),
        model: m.model,
        links: m.links || [],
        visuals: m.visuals || [],
      }));
    if (!clean.length) return;
    if (!sessionId) sessionId = "s_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
    const firstUser = clean.find((m) => m.role === "user")?.content || say("新对话", "New chat");
    const title = firstUser.replace(/\s+/g, " ").slice(0, 26);
    const all = loadSessions().filter((s) => s.id !== sessionId);
    all.unshift({ id: sessionId, title, updatedAt: Date.now(), messages: clean });
    try {
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(all.slice(0, 12)));
    } catch {}
    renderHistoryMenu();
  }
  function renderHistoryMenu() {
    const host = $("historyList");
    if (!host) return;
    const all = loadSessions();
    if (!all.length) {
      host.innerHTML = `<p class="history-empty">${e(say("暂无历史会话", "No saved chats"))}</p>`;
      return;
    }
    host.innerHTML = all
      .map(
        (s) =>
          `<div class="history-item${s.id === sessionId ? " is-active" : ""}"><button type="button" class="history-open" data-session-open="${e(s.id)}"><strong>${e(s.title)}</strong><small>${clock(s.updatedAt)}</small></button><button type="button" class="history-del" data-session-del="${e(s.id)}" aria-label="删除">×</button></div>`,
      )
      .join("");
  }

  let equipmentScope = null,
    queuedContext = null;
  const conversations = new Map();
  const scopeKey = () => equipmentScope || "real";
  const ICONS = {
    overview:
      '<ellipse cx="10" cy="5" rx="6" ry="2.5"/><path d="M4 5v10c0 1.4 2.7 2.5 6 2.5s6-1.1 6-2.5V5M4 10c0 1.4 2.7 2.5 6 2.5s6-1.1 6-2.5"/>',
    day: '<rect x="3" y="4" width="14" height="13" rx="2"/><path d="M3 8h14M7 2v4M13 2v4M7 12h2"/>',
    threshold:
      '<path d="M2 14h16M2 6h16" stroke-dasharray="2 2"/><path d="M3 12l4-5 3 3 3-6 4 9"/>',
    sample: '<circle cx="10" cy="10" r="7"/><path d="M10 6v4l3 2"/>',
    life: '<path d="M10 3a7 7 0 1 0 7 7"/><path d="M10 6v4h4M14 3h3v3"/>',
    status: '<path d="M2 10h3l2-5 3 10 2-5h6"/>',
    plan: '<path d="M4 4h12v13H4zM7 8h6M7 11h6M7 14h3"/>',
  };
  // Questions span the whole dataset; only the last one is about the page sample.
  const REAL_PROMPTS = [
    {
      icon: "overview",
      title: ["数据概况", "Data overview"],
      desc: ["覆盖日期、记录时长与运行最久的日子", "Coverage, recorded hours, busiest days"],
      prompt: [
        "现在一共有哪些实测数据？覆盖哪些日期，哪几天带电运行最久？",
        "What instrument data is available? Which dates are covered and which days ran longest?",
      ],
    },
    {
      icon: "day",
      title: ["最新一天巡检", "Latest day check"],
      desc: ["带电时长、阈值越界与数据质量", "Energized time, exceedances, data quality"],
      prompt: [
        "检查数据中最新一天的运行情况：带电时长、阈值越界和数据质量，列出最需要关注的问题。",
        "Review the latest day in the data: energized time, threshold exceedances and data quality. List what needs attention most.",
      ],
    },
    {
      icon: "threshold",
      title: ["越界排查", "Threshold review"],
      desc: ["最近一周越界最多的参数与最长片段", "Most-exceeded inputs and longest episodes"],
      prompt: [
        "数据最后一周里哪些参数越界最多？最长的越界片段是什么时候、持续多久？",
        "In the last week of data, which inputs exceeded thresholds most, and when was the longest episode?",
      ],
    },
    {
      icon: "sample",
      title: ["检查当前样本", "Review this sample"],
      desc: ["页面所选这一秒的 28 项读数", "The 28 readings of the selected second"],
      prompt: [
        "检查当前样本的 28 项读数，指出超出阈值的参数，区分瞬时越界与尚未确认的故障。",
        "Review the 28 readings of the current sample. Point out exceedances without treating them as confirmed faults.",
      ],
    },
  ];
  const EQUIPMENT_PROMPTS = [
    {
      icon: "life",
      title: ["诊断当前双预测", "Diagnose dual forecast"],
      desc: ["电极剩余带电时间、距送粉异常时间与 FMEA 排查", "Electrode life, feed ETA & FMEA checks"],
      prompt: [
        "查询当前电极剩余带电时间、距送粉异常时间和系统健康状态；如有预警，结合离线 FMEA 知识库给出结构化现场排查清单。",
        "Check current electrode working life, time to feed anomaly, and system health; if alerting, provide a structured FMEA on-site checklist.",
      ],
    },
    {
      icon: "status",
      title: ["核查采集与健康", "System & data health"],
      desc: ["采集连接、历史索引容量、模型延迟与超时", "Collector, index storage, model runner health"],
      prompt: [
        "检查当前采集连接、历史数据索引状态和存储容量，以及模型推理延迟或超时情况。",
        "Inspect collector status, historical index storage, and model inference latency or timeouts.",
      ],
    },
    {
      icon: "plan",
      title: ["报警与 Shadow 台账", "Shadow feedback ledger"],
      desc: ["近期人工采纳/延后/忽略统计与 TRL 4 流程", "Recent Shadow feedback & TRL 4 workflow"],
      prompt: [
        "汇总最近的报警 Shadow 人工反馈记录，并结合离线知识库列出 TRL 4 标准报警闭环步骤。",
        "Summarize recent Shadow feedback logs and list the TRL 4 alarm closure workflow from the offline KB.",
      ],
    },
    {
      icon: "overview",
      title: ["实测数据概况", "Instrument data overview"],
      desc: ["历史实测数据的覆盖范围与运行最久的日子", "Coverage and busiest days of recorded data"],
      prompt: [
        "实测数据覆盖哪些日期？哪几天带电运行最久？",
        "Which dates does the instrument data cover, and which days ran longest?",
      ],
    },
  ];
  const icon = (name) =>
    `<svg viewBox="0 0 20 20" aria-hidden="true">${ICONS[name] || ICONS.overview}</svg>`;
  function replay() {
    return equipmentScope
      ? window.parent.HAportal.getChatEquipmentContext(equipmentScope)
      : P2RealContext.read();
  }
  function openContext(context = {}) {
    const next = context.deviceId || null;
    if (next && !["sim-spray-01", "spray-02", "spray-03", "spray-04"].includes(next)) return false;
    if (busy) {
      queuedContext = { deviceId: next, prompt: context.prompt || "" };
      drawContext();
      return true;
    }
    conversations.set(scopeKey(), { messages, draft: $("questionInput").value });
    equipmentScope = next;
    const saved = conversations.get(scopeKey());
    messages = saved?.messages || [];
    const draft = saved?.draft || "";
    const prompt = String(context.prompt || "").slice(0, 6000);
    $("questionInput").value =
      prompt && prompt !== draft
        ? [draft, prompt].filter(Boolean).join("\n").slice(0, 6000)
        : draft;
    queuedContext = null;
    render();
    drawContext();
    updateComposer();
    autosize();
    $("questionInput").focus({ preventScroll: true });
    return true;
  }
  window.P2Chat = { openContext, isBusy: () => busy, getScope: () => equipmentScope };

  // Escape first, then apply the small Markdown subset local models usually emit.
  function inline(text) {
    return text
      .split(/(`[^`\n]+`)/g)
      .map((part) =>
        /^`[^`\n]+`$/.test(part)
          ? `<code>${part.slice(1, -1)}</code>`
          : part
              .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
              .replace(/(^|[^*\w])\*(?!\s)([^*\n]+?)\*(?!\w)/g, "$1<em>$2</em>"),
      )
      .join("");
  }

  // One HTML string per top-level block, so a streaming answer can update only its last block.
  function blocks(source) {
    const lines = e(source).replace(/\r\n?/g, "\n").split("\n");
    const item = /^\s*([-*+]|\d+[.)])\s+/;
    const html = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (/^\s*```/.test(line)) {
        const code = [];
        i++;
        while (i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i++]);
        i++;
        html.push(`<pre><code>${code.join("\n")}</code></pre>`);
        continue;
      }
      const heading = /^(#{1,6})\s+(.*)$/.exec(line);
      if (heading) {
        const level = Math.min(5, heading[1].length + 2);
        html.push(`<h${level}>${inline(heading[2])}</h${level}>`);
        i++;
        continue;
      }
      if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
        html.push("<hr>");
        i++;
        continue;
      }
      if (
        /^\s*\|.*\|\s*$/.test(line) &&
        i + 1 < lines.length &&
        /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])
      ) {
        const cells = (text) =>
          text
            .trim()
            .replace(/^\||\|$/g, "")
            .split("|")
            .map((cell) => inline(cell.trim()));
        const head = cells(line);
        const body = [];
        i += 2;
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) body.push(cells(lines[i++]));
        html.push(
          `<div class="md-table"><table><thead><tr>${head.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${body.map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`,
        );
        continue;
      }
      if (item.test(line)) {
        const ordered = /^\s*\d/.test(line),
          first = parseInt(line, 10);
        const entries = [];
        while (i < lines.length && item.test(lines[i])) {
          entries.push(lines[i++].replace(item, ""));
          while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !item.test(lines[i]))
            entries[entries.length - 1] += " " + lines[i++].trim();
        }
        const start = ordered && first > 1 ? ` start="${first}"` : "";
        const tag = ordered ? "ol" : "ul";
        html.push(
          `<${tag}${start}>${entries.map((entry) => `<li>${inline(entry)}</li>`).join("")}</${tag}>`,
        );
        continue;
      }
      if (/^&gt;\s?/.test(line)) {
        const quote = [];
        while (i < lines.length && /^&gt;\s?/.test(lines[i]))
          quote.push(lines[i++].replace(/^&gt;\s?/, ""));
        html.push(`<blockquote>${inline(quote.join("<br>"))}</blockquote>`);
        continue;
      }
      if (!line.trim()) {
        i++;
        continue;
      }
      const paragraph = [line];
      i++;
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\s*(```|#{1,6}\s|&gt;|\|)/.test(lines[i]) &&
        !item.test(lines[i])
      )
        paragraph.push(lines[i++]);
      html.push(`<p>${inline(paragraph.join("<br>"))}</p>`);
    }
    return html;
  }
  const markdown = (source) => blocks(source).join("");

  // Keep source IDs in the raw conversation for server verification, but hide
  // protocol markup in the answer, streaming preview and copied text alike.
  function displayAnswer(content, partial = false) {
    let text = String(content || "").replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, "");
    text = text.replace(/[ \t]*\[(?:E|KB)\d+(?:\s*[,，、]\s*(?:E|KB)?\d+)*\](?!\()/gi, "");
    if (partial) text = text.replace(/(?:<t(?:h(?:i(?:n(?:k>?)?)?)?)?|[ \t]*\[(?:(?:E|KB)\d*(?:\s*[,，、]\s*(?:E|KB)?\d*)*)?)$/i, "");
    return text;
  }
  function answer(content) {
    return markdown(displayAnswer(content).trim());
  }

  const TOOL_LABELS = {
    get_data_coverage: ["数据覆盖范围", "Data coverage"],
    get_instrument_snapshot: ["样本读数", "Sample readings"],
    get_parameter_statistics: ["参数统计", "Parameter statistics"],
    get_parameter_trend: ["参数趋势", "Parameter trend"],
    find_threshold_events: ["阈值越界", "Threshold events"],
    get_data_quality: ["数据质量", "Data quality"],
    get_threshold_rules: ["阈值规则", "Threshold rules"],
    get_equipment_status: ["设备状态", "Equipment status"],
    get_live_status: ["现场实时状态", "Live status"],
    get_gun_change_records: ["换枪记录", "Gun change records"],
    get_dual_forecast_status: ["双剩余时间预测", "Dual forecast"],
    get_alarm_and_shadow_summary: ["报警与反馈台账", "Shadow summary"],
    get_system_health_and_diagnostics: ["系统健康检查", "System health"],
    search_knowledge_base: ["离线工艺知识库", "Offline KB"],
    draft_inspection_checklist: ["排查清单", "Checklist"],
    find_gun_change_candidates: ["换枪推断", "Gun-change candidates"],
    get_gun_usage_periods: ["喷枪使用时段", "Gun usage periods"],
    get_day_summary: ["单日运行概况", "Day summary"],
    compare_periods: ["时段对比", "Period comparison"],
    rank_parameter_days: ["按天参数排名", "Daily parameter ranking"],
    compare_event_context: ["异常前后对比", "Event context"],
  };
  const short = (t) => (typeof t === "string" ? t.replace("T", " ").slice(5, 16) : "");
  function toolLine(step) {
    const [zh, en] = TOOL_LABELS[step.name] || [step.name, step.name];
    const a = step.arguments || {};
    const fields = [].concat(a.fields || a.field || []).filter((f) => f && f !== "all");
    const range = a.start ? `${short(a.start)} → ${short(a.end)}` : a.time ? short(a.time) : "";
    const day = a.date ? a.date : "";
    const detail = [fields.join(", "), range || day].filter(Boolean).join(" · ");
    return `<li class="${step.ok ? "is-done" : "is-failed"}"><i aria-hidden="true"></i><span>${e(say(zh, en))}</span>${detail ? `<small>${e(detail)}</small>` : ""}${step.ok ? "" : `<small class="step-error">${e(step.error || "")}</small>`}</li>`;
  }
  function steps() {
    return "";
  }
  function verifyBadge() {
    return "";
  }
  function links(list, index) {
    if (!list?.length) return "";
    return `<div class="agent-links">${list
      .map(
        (l, i) =>
          `<button type="button" data-message="${index}" data-link="${i}"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 15l4-5 3 3 4-6 3 4"/></svg>${e(l.label)}</button>`,
      )
      .join("")}</div>`;
  }
  function statsLine(m) {
    const s = m.stats;
    if (!s) return "";
    const title = s.tokens_per_second ? `${s.tokens_per_second} tok/s` : "";
    return `<small class="agent-stats" title="${e(title)}">${e(`${s.seconds} ${say("秒", "s")}`)}</small>`;
  }
  function openLink(link) {
    if (!link?.start) return;
    const portal = window.parent !== window ? window.parent.HAportal : null;
    if (portal?.exploreData) return portal.exploreData(link.start, link.end, link.fields || []);
    try {
      const saved = JSON.parse(sessionStorage.getItem("phase2SimpleDataView")) || {};
      const fieldKeys = link.fields?.length ? link.fields : ["Voltage", "Current"];
      sessionStorage.setItem(
        "phase2SimpleDataView",
        JSON.stringify({ ...saved, start: link.start, end: link.end, fieldKeys, tab: "trends" }),
      );
    } catch {}
    location.href = "/data/?view=trends";
  }

  const clock = (time) =>
    new Date(time).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });

  function pendingLabel() {
    const seconds = Math.round((Date.now() - pending.started) / 1000);
    if (pending.queued) return say(`等待模型空闲 · ${seconds} 秒`, `Waiting for the model · ${seconds}s`);
    if (pending.revising && !pending.text)
      return say(
        `正在核对数字与结论并修正 · ${seconds} 秒`,
        `Checking figures and conclusions · ${seconds}s`,
      );
    if (pending.text) return say(`正在生成 · ${seconds} 秒`, `Generating · ${seconds}s`);
    if (pending.reasoning) return say(`正在分析结果 · ${seconds} 秒`, `Analyzing results · ${seconds}s`);
    return pending.tools.length
      ? say(`正在查询数据 · ${seconds} 秒`, `Querying data · ${seconds}s`)
      : say(`正在分析问题 · ${seconds} 秒`, `Reading the question · ${seconds}s`);
  }
  function pendingActivity() {
    if (pending.text) return "";
    if (pending.revising)
      return say("核对数字与原因表述，重新组织回答", "Checking figures and causes, revising the answer");
    return pending.tools.length
      ? say("根据结果继续查询或组织回答", "Reading results")
      : say("理解问题，选择要查询的数据", "Choosing what to query");
  }
  // ---- Streaming -----------------------------------------------------------------------
  // A small text reserve smooths token bursts, with the reveal rate following
  // arrivals. Completed Markdown blocks are cached; only the current block grows.
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  let flowing = false,
    flowAt = 0;
  function queueToken(text) {
    if (!pending) return;
    const now = performance.now();
    pending.text += text;
    pending.tokenEvents = (pending.tokenEvents || 0) + 1;
    if (pending.firstTokenAt == null) pending.firstTokenAt = now;
    pending.lastTokenAt = now;
    pending.releaseAt ??= now;
    if (pending.arrivalAt == null) {
      pending.arrivalAt = now;
      pending.arrivalChars = pending.text.length;
    } else if (now - pending.arrivalAt >= 120) {
      const rate = (pending.text.length - pending.arrivalChars) * 1000 / (now - pending.arrivalAt);
      pending.arrivalRate = (pending.arrivalRate ?? 120) * 0.5 + Math.min(1200, Math.max(24, rate)) * 0.5;
      pending.arrivalAt = now;
      pending.arrivalChars = pending.text.length;
    }
    paint();
  }
  function resetReveal() {
    Object.assign(pending, { text: "", shown: 0, renderedShown: -1, releaseAt: null,
      arrivalAt: null, arrivalChars: 0, arrivalRate: undefined, displayRate: undefined,
      lastTokenAt: undefined, tokenEvents: 0, firstTokenAt: null, metaDirty: true });
  }
  function paint() {
    if (flowing || !pending) return;
    flowing = true;
    flowAt = performance.now();
    requestAnimationFrame(flow);
  }
  function flow(now) {
    flowing = false;
    if (!pending) return;
    const seconds = Math.min(0.05, Math.max(0.001, (now - flowAt) / 1000));
    flowAt = now;
    const waiting = pending.text.length - pending.shown;
    if (waiting < 0) pending.shown = pending.text.length;
    else if (waiting > 0) {
      if (calm.matches) pending.shown = pending.text.length;
      else if (now >= (pending.releaseAt ?? 0)) {
        // Keep a small reserve instead of draining each token faster than the
        // model produces it. The rate follows arrivals; a genuine upstream pause
        // releases the reserve, and completion drains the remaining text.
        const rate = pending.arrivalRate ?? 120;
        const reserve = !pending.complete && now - pending.lastTokenAt < 250
          ? Math.min(12, Math.max(2, rate * 0.05)) : 0;
        const available = waiting;
        const target = pending.complete ? Math.min(1800, Math.max(180, waiting / 0.18))
          : Math.min(1200, Math.max(24, rate * 1.05 + (waiting - reserve) * 2.5));
        pending.displayRate ??= 120;
        pending.displayRate += (target - pending.displayRate) * Math.min(1, seconds * 12);
        pending.shown += Math.min(available, pending.displayRate * seconds);
      }
    }
    const shown = Math.floor(pending.shown);
    if (shown !== pending.renderedShown || pending.metaDirty) {
      const box = $("chatScroll");
      const pinned = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
      updatePending();
      pending.renderedShown = shown;
      pending.metaDirty = false;
      if (pinned) box.scrollTop = box.scrollHeight;
    }
    if (pending.shown < pending.text.length || (!pending.complete && now - pending.lastTokenAt < 450)) {
      flowing = true;
      requestAnimationFrame(flow);
    } else pending.settle?.();
  }
  // The answer is complete: let the reveal finish (briefly) before the final markup replaces it.
  function settled() {
    if (pending) pending.complete = true;
    if (!pending || pending.shown >= pending.text.length) return Promise.resolve();
    return new Promise((done) => {
      const reply = pending;
      let timer;
      const finish = () => { clearTimeout(timer); done(); };
      reply.settle = finish;
      const hidden = () => {
        if (pending !== reply || document.visibilityState === "hidden") {
          reply.shown = reply.text.length;
          finish();
        } else timer = setTimeout(hidden, 500);
      };
      timer = setTimeout(hidden, 500);
      paint();
    });
  }
  // What is shown so far. A surrogate pair is never split, and emphasis or code that is still
  // open is closed for display, so its markers do not flash as literal characters.
  function shownText() {
    let end = Math.floor(pending.shown);
    const code = pending.text.charCodeAt(end - 1);
    if (code >= 0xd800 && code <= 0xdbff) end++;
    let text = pending.text.slice(0, end);
    text = text.replace(/[*`]+$/, "");
    // A table shows once its header and rule have arrived, then row by row; a heading once its
    // text starts. Until then the raw pipes and hashes stay out of sight.
    const rows = text.split("\n");
    if (rows.length > 1 && rows.at(-1) === "") rows.pop(); // the line break after the latest row
    let first = rows.length;
    while (first > 0 && /^\s*\|/.test(rows[first - 1])) first--;
    const run = rows.length - first;
    if (run) {
      const ruled = run >= 2 && /^\s*\|?\s*:?-{2,}/.test(rows[first + 1]) && (run > 2 || /\|\s*$/.test(rows[first + 1]));
      if (!ruled) rows.length = first;
      else if (!/^\s*\|.*\|\s*$/.test(rows.at(-1))) rows.pop();
      text = rows.join("\n");
    } else if (/^#{1,6}\s*$/.test(rows.at(-1))) text = rows.slice(0, -1).join("\n");
    const line = text.slice(text.lastIndexOf("\n") + 1);
    if (!/^\s*```/.test(line)) {
      if ((line.match(/`/g) || []).length % 2) text += "`";
      else if ((line.match(/\*\*/g) || []).length % 2) text += "**";
    }
    return displayAnswer(text, true);
  }
  function closedPrefix(source) {
    let offset = 0, closed = 0, fenced = false;
    for (const line of source.split("\n")) {
      const next = offset + line.length + 1;
      if (/^\s*```/.test(line)) fenced = !fenced;
      else if (!fenced && !line.trim() && next <= source.length) closed = next;
      offset = next;
    }
    return closed;
  }
  function syncBlock(node, next) {
    if (node.nodeType === 3 && next.nodeType === 3) {
      if (next.data.startsWith(node.data)) node.appendData(next.data.slice(node.data.length));
      else node.data = next.data;
      return;
    }
    if (node.nodeType !== next.nodeType || node.nodeName !== next.nodeName) {
      node.replaceWith(next.cloneNode(true));
      return;
    }
    if (node.nodeName === "OL") {
      const start = next.getAttribute("start");
      if (start == null) node.removeAttribute("start"); else node.setAttribute("start", start);
    }
    const children = [...next.childNodes];
    children.forEach((child, index) => {
      const existing = node.childNodes[index];
      if (existing) syncBlock(existing, child); else node.append(child.cloneNode(true));
    });
    while (node.childNodes.length > children.length) node.lastChild.remove();
  }
  function streamInto(host, source) {
    let cache = host._stream;
    if (!cache || !source.startsWith(cache.prefix)) cache = host._stream = { prefix: "", frozen: [] };
    if (cache.source === source) return;
    cache.source = source;
    let tail = source.slice(cache.prefix.length);
    const boundary = closedPrefix(tail);
    if (boundary) {
      cache.frozen.push(...blocks(tail.slice(0, boundary)));
      cache.prefix += tail.slice(0, boundary);
      tail = tail.slice(boundary);
    }
    const list = [...cache.frozen, ...blocks(tail)];
    const nodes = host.children;
    for (let i = 0; i < list.length; i++) {
      const node = nodes[i];
      if (node && node._src === list[i]) continue;
      const holder = document.createElement("template");
      holder.innerHTML = list[i];
      const next = holder.content.firstElementChild;
      if (!next) continue;
      if (node && node.tagName === next.tagName) {
        // Paragraphs, emphasis, list items and table rows keep their DOM nodes.
        syncBlock(node, next);
        node._src = list[i];
      } else {
        next._src = list[i];
        if (node) node.replaceWith(next);
        else {
          next.classList.add("md-in");
          host.append(next);
        }
      }
    }
    while (host.children.length > list.length) host.lastElementChild.remove();
  }

  const geminiShimmer =
    '<div class="gemini-shimmer" aria-label="正在生成回答"><span style="width:82%"></span><span style="width:94%"></span><span style="width:58%"></span></div>';

  function speedBadge(stats) {
    if (!stats) return "";
    const parts = [];
    if (Number.isFinite(stats.tokens_per_second) && stats.tokens_per_second > 0) {
      parts.push(`${stats.tokens_per_second.toFixed(1)} tok/s`);
    }
    if (Number.isFinite(stats.tokens) && stats.tokens > 0) {
      parts.push(`${stats.tokens} tokens`);
    }
    if (Number.isFinite(stats.seconds) && stats.seconds > 0) {
      parts.push(`${stats.seconds.toFixed(1)}s`);
    }
    return parts.length ? `<span class="token-speed">${e(parts.join(" · "))}</span>` : "";
  }

  function updatePending() {
    if (!pending) return;
    const body = document.querySelector(".chat-message.is-pending .message-body");
    if (!body) return;
    let reply = body.querySelector(".markdown");
    const shimmer = body.querySelector(".gemini-shimmer");
    let liveMeta = body.querySelector(".token-speed-live");
    const text = pending.text ? shownText() : "";
    if (text) {
      shimmer?.remove();
      if (!reply) {
        reply = document.createElement("div");
        reply.className = "markdown is-streaming";
        body.prepend(reply);
      }
      streamInto(reply, text);
      if (pending.firstTokenAt != null) {
        const elapsed = Math.max(0.15, (performance.now() - pending.firstTokenAt) / 1000);
        const estTps = (pending.tokenEvents || 0) / elapsed;
        if (!liveMeta) {
          liveMeta = document.createElement("div");
          liveMeta.className = "token-speed token-speed-live";
          body.append(liveMeta);
        }
        liveMeta.textContent = estTps > 0.5
          ? say(`实时流式输出 · 约 ${estTps.toFixed(1)} tok/s`, `Streaming · ~${estTps.toFixed(1)} tok/s`)
          : say("实时流式输出中…", "Streaming…");
      }
    } else {
      reply?.remove();
      liveMeta?.remove();
      if (!shimmer) body.insertAdjacentHTML("beforeend", geminiShimmer);
    }
  }

  const johnAvatar =
    '<span class="avatar" aria-hidden="true"><img src="/static/img/vega.svg" alt="" /></span>';
  const copyIcon =
    '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="7" y="7" width="9" height="9" rx="2"/><path d="M13 7V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2"/></svg>';
  const retryIcon =
    '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M16 10a6 6 0 1 1-1.6-4.1M16 4v3.5h-3.5"/></svg>';
  // `from`: messages from this index on are new and animate in; so does the pending answer
  // when `arriving`. Everything else is redrawn in place without replaying its entrance.
  function render({ from = Infinity, arriving = false } = {}) {
    const empty = messages.length === 0 && !pending;
    $("chatWelcome").hidden = !empty;
    $("chatMain").classList.toggle("is-empty", empty);
    const waiting = pending
      ? `<article class="chat-message assistant is-pending${arriving ? " is-new" : ""}">${johnAvatar}<div class="message-body">${geminiShimmer}</div></article>`
      : "";
    const last = messages.length - 1;
    $("conversation").innerHTML =
      messages
        .map((m, index) => {
          if (pending?.retryIndex === index) return waiting;
          if (m.role === "user")
            return `<article class="chat-message user${index >= from ? " is-new" : ""}"><div class="bubble">${e(m.content)}</div></article>`;
          if (m.error)
            return `<article class="chat-message assistant is-error"><span class="avatar" aria-hidden="true">!</span><div class="message-body"><p>${e(m.content)}</p><div class="message-actions"><button type="button" class="gemini-act-btn" data-retry="${index}" title="${e(say("重试", "Retry"))}">${retryIcon}</button></div></div></article>`;
          const regenerate =
            index === last && !pending
              ? `<button type="button" class="gemini-act-btn" data-retry="${index}" title="${e(say("重新生成", "Regenerate"))}">${retryIcon}</button>`
              : "";
          const visualsHtml =
            window.P2VegaVisuals && m.visuals?.length ? window.P2VegaVisuals.renderHtml(m.visuals) : "";
          const hasVisualLink = Array.isArray(m.visuals) && m.visuals.some((v) => v?.link);
          return `<article class="chat-message assistant" data-msg-index="${index}">${johnAvatar}<div class="message-body"><div class="markdown">${answer(m.content)}</div>${visualsHtml}${hasVisualLink ? "" : links(m.links, index)}<footer class="message-footer"><div class="message-actions"><button type="button" class="gemini-act-btn" data-copy="${index}" title="${e(say("复制", "Copy"))}">${copyIcon}</button>${regenerate}${m.stopped ? `<small>${e(say("已停止", "Stopped"))}</small>` : ""}</div>${speedBadge(m.stats)}</footer></div></article>`;
        })
        .join("") + (pending?.retryIndex == null ? waiting : "");
    if (window.P2VegaVisuals) {
      $("conversation").querySelectorAll("[data-msg-index]").forEach((el) => {
        const m = messages[Number(el.dataset.msgIndex)];
        if (m?.visuals?.length) window.P2VegaVisuals.bindLinks(el, m.visuals, openLink);
      });
    }
  }

  function scrollToEnd() {
    const box = $("chatScroll");
    requestAnimationFrame(() => box.scrollTo({ top: box.scrollHeight, behavior: "smooth" }));
  }

  function autosize() {
    const input = $("questionInput");
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 200) + "px";
  }

  function updateComposer() {
    const input = $("questionInput");
    input.disabled = false;
    input.placeholder = say("输入你的问题…", "Ask a question…");
    $("sendMessage").hidden = busy;
    $("stopMessage").hidden = !busy;
    $("sendMessage").disabled = !connected || busy || !input.value.trim();
    $("chatModel").disabled = !connected || busy;
    $("newChat").disabled = busy;
    document.querySelectorAll("[data-prompt]").forEach((b) => {
      b.disabled = busy;
      b.setAttribute("aria-disabled", String(busy));
    });
  }

  function drawContext() {
    const equipment = !!equipmentScope;
    const simulated = equipmentScope === "sim-spray-01";
    const deviceName = equipment ? say("喷涂设备 ", "Spray unit ") + equipmentScope.slice(-2) : "";
    $("contextScope").textContent = equipment ? deviceName : say("实测数据", "Instrument data");
    // Keep equipment availability visible without a dataset-summary line.
    $("contextDescription").hidden = !equipment;
    $("contextDescription").textContent = equipment
      ? simulated
        ? (companyLive ? say("公司现场", "Company live data") : say("模拟数据", "Simulation"))
        : say("暂无数据", "No readings")
      : "";
    $("contextToReal").hidden = !equipment;
    $("contextToReal").disabled = busy;
    $("contextToReal").textContent = say("切换到实测数据", "Use instrument data");
    $("contextQueued").hidden = !queuedContext;
    $("contextQueued").textContent = queuedContext
      ? say("当前回答完成后切换对话范围", "Switching context after the current answer")
      : "";
    const pick = (pair) => say(pair[0], pair[1]);
    $("starterPrompts").innerHTML = (equipment ? EQUIPMENT_PROMPTS : REAL_PROMPTS)
      .map(
        (p) =>
          `<button type="button" data-prompt="${e(p.prompt[0])}" data-prompt-en="${e(p.prompt[1])}"${busy ? " disabled" : ""}><span class="prompt-icon">${icon(p.icon)}</span><strong>${e(pick(p.title))}</strong><small>${e(pick(p.desc))}</small></button>`,
      )
      .join("");
  }

  function welcomeLabels() {
    const en = window.HAi18n?.get() === "en";
    document.querySelectorAll("[data-zh]").forEach((el) => {
      el.textContent = el.dataset[en ? "en" : "zh"];
    });
    drawContext();
    updateComposer();
    $("connectionState").textContent =
      $("connectionPill").dataset.state === "checking"
        ? say("正在检查本地模型", "Checking model")
        : connected
          ? say("已连接", "Connected")
          : say("未连接", "Offline");
  }

  async function check() {
    $("connectionPill").dataset.state = "checking";
    $("connectionState").textContent = say("正在检查本地模型", "Checking model");
    let s;
    try {
      s = await api("/api/agent/status");
    } catch {
      s = { connected: false, service_running: false, models: [], message: "无法读取连接状态" };
    }
    connected = !!s.connected;
    companyLive = s.mode === 'company_live';
    models = s.models || [];
    $("connectionPill").dataset.state = connected
      ? "online"
      : s.service_running
        ? "partial"
        : "offline";
    $("connectionState").textContent = connected
      ? say("已连接", "Connected")
      : say("未连接", "Offline");
    $("connectionPill").title = s.message || (connected ? "本地模型已连接" : "本地模型未连接");
    $("connectionDetail").textContent =
      s.message ||
      (connected ? `${models.length} 个本地模型可用` : "请启动本地 Ollama 后重新检查。");
    const current = $("chatModel").value,
      preferred = localStorage.getItem(MODEL_KEY);
    const rawProfiles = s.model_profiles;
    const profileOf = (m) =>
      Array.isArray(rawProfiles)
        ? rawProfiles.find((x) => x.name === m)
        : rawProfiles && typeof rawProfiles === "object"
          ? rawProfiles[m]
          : null;
    const formatModel = (m) => {
      const p = profileOf(m);
      const size = p?.parameter_size || (Number.isFinite(p?.params_b) ? `${p.params_b}B` : "");
      const quant = p?.quantization || p?.quant || "";
      return size ? `${m} (${size}${quant ? " " + quant : ""})` : m;
    };
    $("chatModel").innerHTML = models.length
      ? `<option value="auto">${e(say("智能路由（快/深自动）", "Auto router (Fast/Deep)"))}</option>` +
        models.map((m) => `<option value="${e(m)}">${e(formatModel(m))}</option>`).join("")
      : "<option>等待连接本地模型</option>";
    const choices = [current, preferred, "auto", s.default_model];
    for (const choice of choices)
      if (choice === "auto" || models.includes(choice)) {
        $("chatModel").value = choice;
        break;
      }
    updateComposer();
    drawContext();
  }

  function tick() {
    const label = $("pendingTimer");
    if (label && pending) label.textContent = pendingLabel();
  }

  // Page context tells the agent what "this sample" or "this range" means.
  function agentContext(context) {
    const out = {};
    if (context?.data_source === "equipment") {
      for (const key of ["device_id", "session_id", "simulation_model", "maintenance_plans"])
        out[key] = context[key];
    } else if (context?.source) {
      out.source = context.source;
      out.time = context.time;
    }
    try {
      const view = window.parent !== window ? window.parent.HAportal?.getDataView?.() : null;
      if (view) out.data_view = view;
    } catch {}
    return out;
  }

  async function stream(body, onEvent, signal) {
    const r = await fetch("/api/agent/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Phase2-Request": "1" },
      body: JSON.stringify(body),
      signal,
    });
    if (!r.ok) {
      let t = await r.text();
      try {
        t = JSON.parse(t).detail || t;
      } catch {}
      throw Error(t);
    }
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      for (;;) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines) if (line.trim()) onEvent(JSON.parse(line));
        if (done) break;
      }
      if (buffer.trim()) onEvent(JSON.parse(buffer));
    } finally {
      reader.releaseLock();
    }
  }

  async function ask(retryIndex = null) {
    const retrying = retryIndex != null;
    const userIndex = retrying ? retryIndex - 1 : messages.length - 1;
    if (messages[userIndex]?.role !== "user") return;
    const model = $("chatModel").value;
    const record = (reply) => {
      if (retrying) messages[retryIndex] = reply;
      else messages.push(reply);
    };
    busy = true;
    controller = new AbortController();
    pending = {
      model,
      requestId: Array.from(crypto.getRandomValues(new Uint8Array(16)), (v) => v.toString(16).padStart(2, "0")).join(""),
      started: Date.now(),
      retryIndex,
      tools: [],
      links: [],
      visuals: [],
      text: "",
      shown: 0,
      reasoning: false,
    };
    updateComposer();
    render({ from: retrying ? Infinity : userIndex, arriving: true });
    if (!retrying) scrollToEnd();
    clearInterval(timer);
    timer = setInterval(tick, 1000);
    const context = messages[userIndex].context || replay();
    let failure = null,
      stats = null;
    try {
      // The sample travels in `context`; prefixing it to messages made models treat
      // the sample's source folder as the whole dataset.
      const history = messages
        .slice(0, userIndex + 1)
        .filter((m, index, turns) => !m.error && !m.stopped && !(m.role === "user" && (turns[index + 1]?.error || turns[index + 1]?.stopped)))
        .map(({ role, content }) => ({ role, content: content.slice(0, 6000) }))
        .slice(-23);
      await stream(
        {
          model,
          language: say("zh", "en"),
          think: localStorage.getItem(THINK_KEY) === "1",
          messages: history,
          context: agentContext(context),
          request_id: pending.requestId,
          session_id: sessionId || undefined,
          continuation: messages[userIndex].continuation,
        },
        (event) => {
          if (event.type === "queued") pending.queued = true;
          else if (event.type === "running") pending.queued = false;
          else if (event.type === "token") queueToken(event.text);
          else if (event.type === "retract") {
            resetReveal();
          } else if (event.type === "revise") {
            resetReveal();
            pending.revising = true;
          } else if (event.type === "thinking") {
            // A provider may emit reasoning even with its switch off. Keep one
            // activity state; do not paint the same draft in two separate areas.
            if (pending.reasoning) return;
            pending.reasoning = true;
          }
          else if (event.type === "tool") pending.tools.push(event);
          else if (event.type === "visual" && event.visual) pending.visuals.push(event.visual);
          else if (event.type === "link") {
            const identity = (link) => JSON.stringify([link.start, link.end, link.fields, link.view]);
            if (!pending.links.some((link) => identity(link) === identity(event)) && pending.links.length < 4)
              pending.links.push(event);
          } else if (event.type === "done") {
            stats = event;
            if (event.session_id && !sessionId) sessionId = event.session_id;
          } else if (event.type === "error") failure = event.message;
          if (event.type !== "token") pending.metaDirty = true;
          paint();
        },
        controller.signal,
      );
    } catch (error) {
      if (error.name !== "AbortError")
        failure = error.message || "本地模型未返回结果，请检查连接后重试。";
    }
    const stopped = controller.signal.aborted;
    if (!stopped && !failure) await settled();
    if (!stopped && !failure && !stats)
      failure = say("回答传输中断，请重试。", "The answer was interrupted. Please retry.");
    if (pending.text.trim() && (!failure || stopped)) {
      record({
        role: "assistant",
        content: pending.text,
        tools: pending.tools,
        links: pending.links,
        visuals: pending.visuals,
        stats,
        stopped,
        model,
        time: Date.now(),
      });
      saveCurrentSession();
    } else {
      record({
        role: "assistant",
        error: true,
        content: stopped
          ? say("已停止生成。", "Generation stopped.")
          : failure || say("模型没有给出回答。", "The model returned no answer."),
        time: Date.now(),
      });
    }
    clearInterval(timer);
    controller = null;
    pending = null;
    busy = false;
    const box = $("chatScroll");
    const pinned = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    render();
    if (pinned) box.scrollTop = box.scrollHeight;
    updateComposer();
    if (queuedContext) openContext(queuedContext);
  }

  async function send(text) {
    const question = (text ?? $("questionInput").value).trim();
    if (!connected || busy || !question) return;
    busy = true;
    updateComposer();
    // Resolve the selected context before sending, so retries retain this exact sample.
    let context = {};
    try {
      if (equipmentScope) context = replay();
      else {
        try {
          const sample = await api(`/api/real/monitor?${P2RealContext.query()}`);
          context = P2RealContext.write(sample.source.id, sample.timestamp);
        } catch {
          context = {};
        }
      }
      drawContext();
    } catch {
      context = {};
    }
    messages.push({
      role: "user",
      content: question.slice(0, 6000),
      time: Date.now(),
      context,
      continuation: [...messages].reverse().find((m) => m.stats?.continuation)?.stats.continuation,
    });
    $("questionInput").value = "";
    autosize();
    await ask();
  }

  async function copy(text, button) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement("textarea");
      area.value = text;
      document.body.append(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    const prev = button.innerHTML;
    button.classList.add("is-copied");
    button.setAttribute("aria-label", say("已复制", "Copied"));
    setTimeout(() => {
      button.classList.remove("is-copied");
      button.innerHTML = prev;
    }, 1200);
  }

  guard(async () => {
    $("contextToReal").onclick = () => openContext();
    $("refreshConnection").onclick = guard(check);
    $("newChat").onclick = () => {
      if (busy) return;
      saveCurrentSession();
      sessionId = null;
      messages = [];
      render();
      renderHistoryMenu();
      $("questionInput").value = "";
      autosize();
      updateComposer();
      $("questionInput").focus();
    };
    const historyEl = $("chatHistory");
    const historyList = $("historyList");
    if (historyList) {
      historyList.onclick = (ev) => {
        if (busy) return;
        const del = ev.target.closest("[data-session-del]");
        if (del) {
          const id = del.dataset.sessionDel;
          const next = loadSessions().filter((s) => s.id !== id);
          try { localStorage.setItem(SESSIONS_KEY, JSON.stringify(next)); } catch {}
          if (sessionId === id) {
            sessionId = null;
            messages = [];
            render();
          }
          renderHistoryMenu();
          return;
        }
        const openBtn = ev.target.closest("[data-session-open]");
        if (openBtn) {
          const picked = loadSessions().find((s) => s.id === openBtn.dataset.sessionOpen);
          if (picked) {
            saveCurrentSession();
            sessionId = picked.id;
            messages = picked.messages || [];
            render();
            renderHistoryMenu();
            if (historyEl) historyEl.open = false;
          }
        }
      };
    }
    $("chatModel").onchange = () => localStorage.setItem(MODEL_KEY, $("chatModel").value);
    $("chatThink").checked = localStorage.getItem(THINK_KEY) === "1";
    $("chatThink").onchange = () =>
      localStorage.setItem(THINK_KEY, $("chatThink").checked ? "1" : "0");
    const stop = () => {
      if (!pending) return;
      fetch("/api/agent/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Phase2-Request": "1" },
        body: JSON.stringify({ request_id: pending.requestId }),
        keepalive: true,
      }).catch(() => {});
      controller?.abort();
    };
    $("stopMessage").onclick = stop;
    window.addEventListener("pagehide", stop);
    $("chatForm").onsubmit = (ev) => {
      ev.preventDefault();
      guard(send)();
    };
    $("questionInput").oninput = () => {
      autosize();
      updateComposer();
    };
    $("questionInput").onkeydown = (ev) => {
      // Enter also confirms IME candidates; only a plain Enter sends.
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing && ev.keyCode !== 229) {
        ev.preventDefault();
        guard(send)();
      }
    };
    $("conversation").onclick = guard(async (ev) => {
      const linkButton = ev.target.closest("[data-link]");
      if (linkButton)
        return openLink(
          messages[Number(linkButton.dataset.message)]?.links?.[Number(linkButton.dataset.link)],
        );
      const copyButton = ev.target.closest("[data-copy]");
      if (copyButton) return copy(displayAnswer(messages[Number(copyButton.dataset.copy)].content).trim(), copyButton);
      const retry = ev.target.closest("[data-retry]");
      if (retry && !busy && connected) {
        const index = Number(retry.dataset.retry);
        if (
          Number.isInteger(index) &&
          (messages[index]?.error || index === messages.length - 1) &&
          messages[index - 1]?.role === "user"
        )
          await ask(index);
      }
    });
    document.addEventListener("pointerdown", (event) => {
      if (!event.target.closest("#chatSettings")) $("chatSettings").open = false;
      if ($("chatHistory") && !event.target.closest("#chatHistory")) $("chatHistory").open = false;
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        $("chatSettings").open = false;
        if ($("chatHistory")) $("chatHistory").open = false;
      }
    });
    // Starter cards are re-rendered per scope, so listen on their container.
    $("starterPrompts").onclick = (event) => {
      const button = event.target.closest("[data-prompt]");
      if (!button || busy) return;
      $("questionInput").value =
        window.HAi18n?.get() === "en" ? button.dataset.promptEn : button.dataset.prompt;
      autosize();
      updateComposer();
      $("questionInput").focus();
    };
    P2.bindPrefs(welcomeLabels);
    welcomeLabels();
    window.addEventListener("phase2:visible", () => {
      drawContext();
      autosize();
    });
    window.addEventListener("phase2:real-context", drawContext);
    window.addEventListener("resize", autosize);
    setInterval(() => {
      if (!connected && !busy && !document.hidden && !window.__haPortalHidden) guard(check)();
    }, 15000);
    // Restore latest saved session on load so refreshes keep conversation history
    const savedSessions = loadSessions();
    if (savedSessions.length && !messages.length) {
      sessionId = savedSessions[0].id;
      messages = savedSessions[0].messages || [];
    }
    renderHistoryMenu();
    render();
    await check();
  })();
})();
