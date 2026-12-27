/* Vega: the overview briefing, data-quality summary and a door into AI chat, which owns conversations. */
(() => {
  "use strict";
  if (window !== window.top || !document.getElementById("johnDock")) return;
  const $ = (id) => document.getElementById(id);
  const say = (zh, en) => (document.documentElement.lang.startsWith("en") ? en : zh);
  let lastTrigger = null;
  const panel = document.createElement("dialog");
  panel.id = "johnPanel";
  panel.className = "john-panel ds-sheet";
  panel.setAttribute("aria-labelledby", "johnTitle");
  panel.innerHTML = `<header class="john-header"><img src="/static/img/vega.svg?v=20261127-orbit" alt=""><div><h2 id="johnTitle">Vega</h2><p id="johnRole"></p></div><button id="johnClose" class="ds-btn ds-btn--icon" type="button"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <section id="johnBrief" class="john-brief" aria-live="polite"><header><h3 id="johnBriefTitle"></h3><span id="johnBriefDate"></span></header>
      <div id="johnNote" class="john-note" hidden><p id="johnNoteText"></p><small id="johnNoteMeta"></small></div>
      <dl id="johnMetrics" class="john-metrics"></dl><div id="johnFindings" class="john-findings"></div>
      <button id="johnSuggestions" class="john-suggestions" type="button" hidden></button><p id="johnBriefState" class="john-brief-state"></p></section>
    <div id="johnAlert" class="john-alert" hidden><strong id="johnAlertText" role="status"></strong><button id="johnInspect" class="ds-btn ds-btn--text ds-btn--sm" type="button"></button></div>
    <section id="johnQuality" class="john-quality" hidden><h3 id="johnQualityTitle"></h3><p id="johnQualityRange"></p><strong id="johnQualityText" role="status"></strong><button id="johnQualityOpen" class="ds-btn ds-btn--tonal ds-btn--sm" type="button"></button></section>
    <div class="john-actions"><button id="johnPlan" class="ds-btn ds-btn--tonal" type="button"></button><button id="johnChat" class="ds-btn ds-btn--filled" type="button"></button></div>`;
  document.body.append(panel);
  const floating = document.createElement("button");
  floating.id = "johnReturn";
  floating.className = "john-return ds-fab";
  floating.innerHTML = '<img src="/static/img/vega.svg?v=20261127-orbit" alt=""><span class="john-notification" aria-hidden="true">!</span>';
  floating.type = "button";
  floating.ariaHasPopup = "dialog";
  document.body.append(floating);
  const selection = () => HAportal.getEquipmentSelection();
  // Briefing: facts load from the program; Vega's note is optional and verified.
  let brief = null,
    briefError = false,
    note = null,
    noteState = "idle";
  const fmt = (value, digits = 1) =>
    value == null
      ? "—"
      : Number(value).toLocaleString(say("zh-CN", "en-GB"), { maximumFractionDigits: digits });
  const shortDay = (date) => date.slice(5).replace("-", "/");
  function metric(label, value, unit, sub, tone = "") {
    const box = document.createElement("div");
    box.dataset.tone = tone;
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    const strong = document.createElement("strong");
    strong.textContent = value;
    const suffix = document.createElement("span");
    suffix.textContent = unit;
    dd.append(strong, suffix);
    box.append(dt, dd);
    if (sub) {
      const small = document.createElement("small");
      small.textContent = sub;
      box.append(small);
    }
    return box;
  }
  function drawBrief() {
    $("johnBriefTitle").textContent = say("最新数据日简报", "Latest-day briefing");
    $("johnBrief").dataset.state = brief ? "ready" : briefError ? "error" : "loading";
    $("johnBriefState").textContent = brief
      ? ""
      : briefError
        ? say("实测数据尚未就绪，暂无简报。", "Instrument data is not ready yet.")
        : say("正在汇总实测数据…", "Summarising instrument data…");
    $("johnBriefState").hidden = !!brief;
    if (!brief) {
      $("johnBriefDate").textContent = "";
      $("johnMetrics").replaceChildren();
      $("johnFindings").replaceChildren();
      $("johnSuggestions").hidden = true;
      $("johnNote").hidden = true;
      return;
    }
    const day = brief.latest;
    $("johnBriefDate").textContent = say(
      `${day.date} · 数据截至 ${brief.data_end.slice(11, 16)}`,
      `${day.date} · data ends ${brief.data_end.slice(11, 16)}`,
    );
    const base = brief.energized_baseline_hours;
    const lower = base != null && day.energized_hours < base - 1;
    $("johnMetrics").replaceChildren(
      metric(
        say("带电时长", "Energized"),
        fmt(day.energized_hours),
        "h",
        base == null
          ? ""
          : say(`近 ${brief.baseline_days} 日均 ${fmt(base)} h`, `${brief.baseline_days}-day avg ${fmt(base)} h`),
        lower ? "watch" : "",
      ),
      metric(
        say("越界样本", "Exceedances"),
        fmt(day.threshold_samples, 0),
        say("秒", "s"),
        "",
        day.threshold_samples ? "watch" : "",
      ),
      metric(say("采集断档", "Gaps"), fmt(day.gaps, 0), say("处", ""), "", ""),
      metric(
        say("无效值", "Invalid"),
        fmt(day.invalid_values, 0),
        "",
        "",
        day.invalid_values ? "watch" : "",
      ),
    );
    const rows = day.rules.slice(0, 3).map((rule) => {
      const b = document.createElement("button");
      b.type = "button";
      const name = document.createElement("span");
      name.textContent = rule.label;
      const count = document.createElement("small");
      count.textContent = say(
        `${rule.episodes} 段 · ${fmt(rule.samples, 0)} 秒`,
        `${rule.episodes} runs · ${fmt(rule.samples, 0)} s`,
      );
      b.append(name, count);
      b.onclick = () => {
        close(false);
        HAportal.exploreData(brief.link.start, brief.link.end, [rule.field]);
      };
      return b;
    });
    if (!rows.length) {
      const ok = document.createElement("p");
      ok.textContent = say("这一天没有阈值越界。", "No threshold exceedances on this day.");
      rows.push(ok);
    }
    $("johnFindings").replaceChildren(...rows);
    const waiting = P2Briefing.pending(brief);
    $("johnSuggestions").hidden = !brief.gun_changes.length;
    const head = document.createElement("strong");
    head.textContent = waiting.length
      ? say(
          `${waiting.length} 条换枪推断待确认`,
          `${waiting.length} gun-change proposals to review`,
        )
      : say("换枪推断已全部处理", "All gun-change proposals reviewed");
    const tail = document.createElement("span");
    tail.textContent = waiting.length
      ? say(
          `最近 ${shortDay(waiting.at(-1).date)} · 去维护日历 →`,
          `latest ${shortDay(waiting.at(-1).date)} · open calendar →`,
        )
      : say("查看维护日历 →", "Open calendar →");
    $("johnSuggestions").replaceChildren(head, tail);
    $("johnSuggestions").dataset.pending = String(waiting.length > 0);
    $("johnNote").hidden = noteState === "idle" || noteState === "dropped";
    $("johnNote").dataset.state = noteState;
    $("johnNoteText").textContent =
      noteState === "ready"
        ? note.text
        : noteState === "loading"
          ? say("Vega 正在写解读…", "Vega is writing a note…")
          : "";
    $("johnNoteMeta").textContent =
      noteState === "ready"
        ? say(
            `Vega 解读 · ${note.model} · 已核对 ${note.verification.checked} 处数字`,
            `Vega's note · ${note.model} · ${note.verification.checked} figures checked`,
          )
        : "";
  }
  function loadBrief() {
    P2Briefing.load()
      .then((data) => {
        if (!data || data.ready === false || !data.latest) {
          brief = null;
          briefError = false;
          drawBrief();
          caption();
          return;
        }
        brief = data;
        briefError = false;
        drawBrief();
        caption();
        if (noteState === "idle" && panel.open) loadNote();
      })
      .catch(() => {
        briefError = true;
        drawBrief();
      });
  }
  function loadNote() {
    noteState = "loading";
    drawBrief();
    fetch("/api/agent/briefing/note", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Phase2-Request": "1" },
      body: JSON.stringify({ language: say("zh", "en") }),
    })
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((data) => {
        note = data;
        // A note whose numbers could not be traced is dropped, not shown.
        noteState = data.text ? "ready" : "dropped";
      })
      .catch(() => (noteState = "dropped"))
      .finally(drawBrief);
  }
  function caption() {
    const dataScope = HAportal.getView() === "data";
    $("johnRole").textContent = dataScope
      ? say("数据质量助手", "Data quality assistant")
      : say("每日简报与维护建议", "Daily briefing & maintenance");
    const quality = HAportal.getDataQuality();
    floating.hidden = dataScope && !!quality?.dialogOpen;
    const qualityAlert = dataScope && quality?.status === "ready" && quality.hasIssues;
    panel.querySelector(".john-actions").hidden = dataScope;
    $("johnQuality").hidden = !dataScope;
    $("johnQualityTitle").textContent = say("实测数据质量", "Instrument data quality");
    $("johnQualityRange").textContent = quality?.range || "";
    $("johnQualityText").textContent =
      quality?.status === "ready"
        ? quality.text
        : quality?.status === "error"
          ? say("检查暂不可用", "Quality check unavailable")
          : say("检查中…", "Checking…");
    $("johnQuality").dataset.review = String(!!qualityAlert);
    $("johnQualityOpen").textContent = say("查看质量记录 →", "View quality records →");
    $("johnQualityOpen").disabled = quality?.status !== "ready";
    const state = P2LiveSession.getState();
    const item = P2EquipmentState.project(state, say("zh", "en"), selection());
    const activeAlert = !dataScope && !!(item.snapshot && !item.stale && item.anomaly.active);
    const alertText = activeAlert ? item.anomaly.text : "";
    const proposals = brief ? P2Briefing.pending(brief).length : 0;
    const accessibleName = qualityAlert
      ? `Vega · ${say("实测数据质量", "Instrument data quality")} · ${quality.text}`
      : activeAlert
        ? `Vega · ${item.name} · ${alertText}`
        : proposals
          ? say(
              `Vega · ${proposals} 条换枪推断待确认`,
              `Vega · ${proposals} gun-change proposals to review`,
            )
          : say("打开 Vega 简报", "Open Vega's briefing");
    $("johnBrief").hidden = dataScope;
    for (const button of [$("johnDock"), floating]) {
      button.dataset.alert = qualityAlert
        ? "quality"
        : activeAlert
          ? "critical"
          : proposals
            ? "briefing"
            : "none";
      button.ariaLabel = accessibleName;
      button.title = accessibleName;
    }
    $("johnAlert").hidden = !activeAlert;
    $("johnInspect").disabled = !activeAlert || state.controlBusy;
    if ($("johnAlertText").textContent !== alertText) $("johnAlertText").textContent = alertText;
  }
  function localize() {
    $("johnClose").ariaLabel = say("关闭 Vega", "Close Vega");
    $("johnPlan").textContent = say("安排维护", "Plan maintenance");
    $("johnPlan").hidden = !!window.P2Auth?.state && !window.P2Auth.can('records.write');
    $("johnChat").textContent = say("深入问 Vega →", "Ask Vega →");
    $("johnInspect").textContent = say("查看异常 →", "Inspect anomaly →");
    floating.ariaLabel = say("打开 Vega 简报", "Open Vega's briefing");
    caption();
    drawBrief();
  }
  function open(trigger = $("johnDock")) {
    lastTrigger = trigger;
    localize();
    if (!panel.open) panel.showModal();
    if (!brief) loadBrief();
    else if (noteState === "idle") loadNote();
  }
  function close(restore = true) {
    panel.close();
    if (restore) lastTrigger?.focus({ preventScroll: true });
  }
  function chat(prompt = "") {
    const deviceId = selection();
    close(false);
    HAportal.openChat({ deviceId, prompt });
  }
  $("johnDock").onclick = (e) => open(e.currentTarget);
  floating.onclick = (e) => open(e.currentTarget);
  $("johnClose").onclick = () => close();
  // From the briefing, Vega's chat starts on the instrument data, not a device.
  $("johnChat").onclick = () => {
    if (HAportal.getView() === "data" || !brief) return chat();
    close(false);
    HAportal.openChat({
      prompt: say(
        `检查 ${brief.latest.date} 的运行情况：带电时长与前几天的对比、阈值越界和数据质量，列出最需要关注的问题。`,
        `Review ${brief.latest.date}: energized time versus previous days, threshold exceedances and data quality. List what needs attention most.`,
      ),
    });
  };
  $("johnSuggestions").onclick = () => {
    close(false);
    HAportal.open("overview");
    P2Maintenance.show("maintenance");
    const waiting = P2Briefing.pending(brief);
    P2Maintenance.focusDate((waiting.at(-1) || brief.gun_changes.at(-1)).date);
  };
  $("johnQualityOpen").onclick = () => {
    caption();
    if ($("johnQualityOpen").disabled) return;
    close(false);
    HAportal.openDataQuality();
  };
  $("johnInspect").onclick = () => {
    caption();
    if ($("johnInspect").disabled) return;
    const deviceId = selection();
    close(false);
    HAportal.openEquipment("anomaly", deviceId, lastTrigger || $("johnDock"));
  };
  $("johnPlan").onclick = () => {
    const id = selection();
    close(false);
    HAportal.open("overview");
    P2Maintenance.add(id);
  };
  panel.addEventListener("cancel", () => lastTrigger?.focus({ preventScroll: true }));
  addEventListener("phase2:equipment-selection", caption);
  addEventListener("phase2:data-quality", caption);
  addEventListener("phase2:view", caption);
  addEventListener("phase2:suggestions", () => {
    caption();
    drawBrief();
  });
  P2LiveSession.subscribe(caption);
  new MutationObserver(localize).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["lang"],
  });
  window.P2John = { open, getContext: () => ({ deviceId: selection() }) };
  localize();
  loadBrief();
})();
