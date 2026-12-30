/* Synchronized instrument lanes and annotation-backed event evidence. Values come from the real-data API. */
(() => {
  "use strict";
  const { $, api, escape: esc } = P2;
  const PAGE_SIZE = 20;
  // Plot geometry shared with the rail in data-studio.css (--axis, axis row).
  const AXIS_LEFT = 52, AXIS_RIGHT = 14, AXIS_HEIGHT = 26, LANE_GAP = 6;
  const narrow = matchMedia("(max-width:800px)"), wideEvents = matchMedia("(min-width:1040px)");
  const say = (zh, en) => P2.lang() === "en" ? en : zh;
  const time = (value) => Date.parse(String(value).replace(" ", "T").slice(0, 19) + "Z");
  const iso = (value) => new Date(value).toISOString().slice(0, 19);
  const clock = (value) => String(value).replace("T", " ").slice(0, 19);
  const number = (value, digits = 2) => P2Display.number(value, digits);
  const query = (path, params, signal) => api(path + "?" + new URLSearchParams(params), { signal });
  let liveMode=document.documentElement.dataset.siteHistory==='true',following=false,rangeSeconds=3600,overviewBusy=false,rangePending=false,queryBusy=false;
  let initialization=null,requestedTab=null,activeQueryKey=null;
  const viewCache=new Map(),previewCache=new Map();
  let activePreviewKey=null;
  let overview, series, statistics, events, start, end, firstStart, timeline, annotations;
  let timelineScope = "week", plotMode = "split", overlayScale = "normalized", overlayScaleManual = false;
  let fieldKeys = ["Voltage", "Current"], draftFields = new Set(fieldKeys), eventField = "all", tab = "trends", offset = 0;
  let focusedEvent = null, eventReturn = null;
  let focusedQuality = null, qualityReturn = null;
  let selectedEvent = 0, preview = null, previewToken = 0, previewController;
  const hiddenSignals = new Set();
  const plotJobs = new WeakMap();
  let laneSignature='';
  let revision = 0, controller, initialTimer, renderFrame;
  const field = (key) => overview?.fields.find((item) => item.key === key);
  const name = (key) => key === "timestamp" ? say("记录缺口", "Recording gap")
    : key === "multiple" ? say("多参数", "Multiple signals")
    : P2.lang() === "en" ? key.replaceAll("_", " ") : field(key)?.name || key;
  const unit = (key) => key === "Conductivity" ? say("μs（原单位待确认）", "μs (source unit unverified)") : field(key)?.unit || "";
  const plotUnit = (key) => key === "Conductivity" ? "μs" : field(key)?.unit || "";
  const legendName = (key) => P2.lang() === "en"
    ? ({"Cooling_water_outlet_temp.":"Outlet water temp.", "Cooling_water_inlet_temp.":"Inlet water temp.", "Cooling_water_flow":"Water flow"}[key] || name(key))
    : name(key);
  const color = (key) => getComputedStyle(document.documentElement).getPropertyValue(key).trim();
  const quality = P2RealQuality.mount({ explore: openQualityEvent, fieldName: name });

  function translate() {
    document.querySelectorAll("[data-zh][data-en]").forEach((element) => {
      element.textContent = say(element.dataset.zh, element.dataset.en);
    });
    $("parameterSearch").placeholder = say("搜索参数", "Search parameters");
    for (const [id, zh, en] of [["parameterSearch", "搜索参数", "Search parameters"], ["parameterOpener", "选择参数", "Select parameter"], ["rangeOpener", "选择时间段", "Choose a time range"], ["realStart", "起始时间", "Start time"], ["windowDuration", "时间跨度", "Time span"], ["previousRange", "上一时间段", "Previous time window"], ["nextRange", "下一时间段", "Next time window"], ["realTimeline", "采集时间轴，拖动选择时间段，左右方向键切换时段", "Recording timeline. Drag to select; use left and right arrows to move the time range."]]) $(id).setAttribute("aria-label", say(zh, en));
    quality.render();
    window.P2GunCycles?.refreshThemeOrLang();
    if (!overview) return;
    renderFields(); renderLabels(); renderLanes(); renderEvents(); renderRules(); updateTimeline(); schedulePlot();
  }

  function renderFields() {
    const focusedKey = document.activeElement?.dataset.field;
    const term = $("parameterSearch").value.trim().toLowerCase();
    const options = tab === "anomalies" ? overview.fields.filter(f => annotations.rules.some(r => r.field === f.key)) : overview.fields;
    const matches = options.filter(f => `${f.name} ${f.key} ${f.group} ${f.unit}`.toLowerCase().includes(term));
    const groupNames = { 电气: "Electrical", 气体: "Gas", 冷却: "Cooling", "料斗 1": "Feeder 1", "料斗 2": "Feeder 2", "环境 / 转台": "Environment / turntable" };
    const item = (key, label) => {
      const checked = tab === "anomalies" ? eventField === key : draftFields.has(key);
      const suffix = tab === "anomalies" && key !== "all" ? `<small>${esc(field(key)?.unit || "")}</small>` : "";
      return `<button type="button" class="parameter-item" data-field="${esc(key)}" role="${tab === "trends" ? "checkbox" : "radio"}" aria-checked="${checked}" ${tab === "trends" && !checked && draftFields.size >= 6 ? "disabled" : ""}><i aria-hidden="true">${checked ? '<svg viewBox="0 0 16 16"><path d="m3 8 3 3 7-7"/></svg>' : ""}</i><span>${esc(label)}</span>${suffix}</button>`;
    };
    $("parameterDialog").dataset.mode = tab === "anomalies" ? "filter" : "channels";
    let html = tab === "anomalies" && !term ? `<section class="parameter-group">${item("all", say("全部参数", "All parameters"))}</section>` : "";
    for (const group of ["电气", "气体", "冷却", "料斗 1", "料斗 2", "环境 / 转台"]) {
      const entries = matches.filter(f => f.group === group);
      if (entries.length) html += `<section class="parameter-group"><h3>${esc(say(group, groupNames[group]))}</h3><div class="parameter-group-items">` + entries.map(f => item(f.key, name(f.key))).join("") + "</div></section>";
    }
    if (tab === "anomalies") {
      html = (!term ? item("all", say("全部参数", "All parameters")) : "") + matches.map(f => item(f.key, name(f.key))).join("");
    }
    $("parameterList").innerHTML = html || `<p class="parameter-no-results">${say("没有匹配参数", "No matching parameters")}</p>`;
    $("parameterList").setAttribute("role", tab === "anomalies" ? "radiogroup" : "group");
    $("parameterList").setAttribute("aria-label", say("可选参数", "Available parameters"));
    if (focusedKey) $("parameterList").querySelector(`[data-field="${CSS.escape(focusedKey)}"]`)?.focus({ preventScroll: true });
    $("parameterCount").textContent = `${options.length} ${say("项可选", "available")}`;
    $("selectionCount").textContent = say(`已选 ${draftFields.size} / 6 项`, `${draftFields.size} / 6 selected`);
    $("applyParameters").disabled = !draftFields.size;
    document.querySelector('.parameter-footer').hidden = tab === "anomalies";
    $("parameterTitle").textContent = tab === "anomalies" ? say("筛选异常参数", "Filter exceptions") : say("选择参数", "Select parameters");
  }

  function renderLabels() {
    $("eventContext").hidden = tab !== "trends" || (!focusedEvent && !focusedQuality);
    $("focusedEventName").textContent = focusedQuality
      ? ({ gap: say("采集断档", "Recording gap"), invalid: say("无效值", "Invalid value"), zero: say("全零读数", "Zero readings") })[focusedQuality.category]
      : focusedEvent ? eventName(focusedEvent) : "";
    $("backToEvents").querySelector("span").textContent = focusedQuality ? say("返回数据质量", "Back to data quality") : say("返回异常记录", "Back to events");
    $("signalName").textContent = tab === "anomalies" ? (eventField === "all" ? say("全部参数", "All parameters") : name(eventField)) : say(`参数 · ${fieldKeys.length}`, `Parameters · ${fieldKeys.length}`);
    document.querySelectorAll('[data-range-seconds]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.rangeSeconds)===rangeSeconds)));
    $("followLatest").setAttribute('aria-pressed',String(following));
    $("followLatest").hidden=!liveMode;
    $("siteRecordsOpen").hidden=!liveMode;
    $("dataRangeBar").hidden=tab!=='trends';
    $("signalRange").textContent = start && end ? `${clock(start).slice(0,16)} — ${clock(end).slice(start.slice(0, 10) === end.slice(0, 10) ? 11 : 0,16)}` : "";
    $("rangeOpener").title = start && end ? `${clock(start)} — ${clock(end)}` : "";
    $("previousRange").disabled = !start || time(start) <= time(overview.start);
    $("nextRange").disabled = !end || time(end) >= time(overview.end);
  }
  function signalCard(key, index) {
    const stats = statistics?.stats?.find(s => s.field === key), overlay = plotMode === "overlay";
    const label = `<i class="lane-swatch${index >= 4 ? " is-dashed" : ""}" aria-hidden="true"></i><span class="signal-name">${esc(name(key))}</span>`;
    const heading = overlay ? `<button type="button" class="signal-toggle" data-legend-field="${esc(key)}" aria-pressed="${!hiddenSignals.has(key)}">${label}</button>` : label;
    return `<article class="signal-card" data-signal="${esc(key)}" style="--lane-ink:${channelColor(index)};--lane-row:${index + 1}"><h3 title="${esc(name(key))} ${esc(unit(key))}">${heading}<small>${esc(unit(key))}</small></h3><p class="signal-reading"><strong data-reading>${stats ? number(stats.mean, 2) : "—"}</strong><span data-reading-label>${say("均值", "Mean")}</span></p><dl class="signal-stats">${[["min", say("最低", "Min")], ["max", say("最高", "Max")], ["count", say("样本", "Samples")]].map(([k, text]) => `<div><dt>${text}</dt><dd data-stat="${k}">${stats ? number(stats[k], k === "count" ? 0 : 2) : "—"}</dd></div>`).join("")}</dl></article>`;
  }
  function renderLanes() {
    if (!overlayScaleManual) overlayScale = new Set(fieldKeys.map(unit)).size > 1 ? "normalized" : "raw";
    const signature=[tab,plotMode,overlayScaleManual,overlayScale,P2.lang(),document.documentElement.dataset.theme,...fieldKeys].join('|');
    if(signature===laneSignature&&$("plotCanvas")){
      for(const card of document.querySelectorAll('.signal-card')){
        const stats=statistics?.stats?.find(s=>s.field===card.dataset.signal);
        card.querySelector('[data-reading]').textContent=stats?number(stats.mean,2):'—';
        for(const node of card.querySelectorAll('[data-stat]'))node.textContent=stats?number(stats[node.dataset.stat],node.dataset.stat==='count'?0:2):'—';
      }return;
    }
    laneSignature=signature;
    if (tab !== "trends") return;
    const existingPlot=$("plotWrap");
    const overlay = plotMode === "overlay";
    if (!overlayScaleManual) overlayScale = new Set(fieldKeys.map(unit)).size > 1 ? "normalized" : "raw";
    $("overlayOptions").hidden = !overlay;
    $("overlayScale").value = overlayScale;
    document.querySelectorAll('[data-plot-mode]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.plotMode === plotMode)));
    const dots = fieldKeys.map((_, i) => `<b style="--lane-ink:${channelColor(i)}" hidden></b>`).join("");
    $("signalStack").className = `signal-stack ${overlay ? "is-overlay" : "is-split"}`;
    $("signalStack").style.setProperty("--lanes", fieldKeys.length);
    // Keep the chart node alive: Plotly may still have internal redraws after react resolves.
    const cards=document.createElement('template');cards.innerHTML=fieldKeys.map(signalCard).join('');
    if(existingPlot){
      $("signalStack").querySelectorAll('.signal-card').forEach(card=>card.remove());
      $("signalStack").prepend(cards.content);$("plotCursor").innerHTML=`<i></i>${dots}<time></time>`;
    }else{
      $("signalStack").replaceChildren(cards.content);
      $("signalStack").insertAdjacentHTML('beforeend',`<div class="plot-wrap" id="plotWrap"><div class="plot-canvas" id="plotCanvas"></div><div class="plot-cursor" id="plotCursor" hidden><i></i>${dots}<time></time></div></div>`);
    }
  }
  function channelColor(index) { return color(`--chart-${index % 4 + 1}`) || color("--accent"); }
  // Split a series at source files and recording gaps so no line bridges missing data.
  function lineGroups(data, key, scale = (value) => value) {
    const groups = new Map();
    for (const row of data.rows) {
      if (!groups.has(row.source_file)) groups.set(row.source_file, []);
      groups.get(row.source_file).push(row);
    }
    const gaps = (data.gaps || []).map(g => ({ start: time(g.start), end: time(g.end) })).sort((a,b) => a.start-b.start);
    return [...groups.values()].map(group => {
      const x = [], y = []; let previous = null, gapIndex = 0;
      for (const row of group) {
        const current = time(row.timestamp), raw = row[key];
        while (gapIndex < gaps.length && gaps[gapIndex].end <= (previous ?? current)) gapIndex++;
        if (previous != null && gapIndex < gaps.length && gaps[gapIndex].start < current && gaps[gapIndex].end > previous) {
          x.push(clock(iso((previous + current) / 2))); y.push(null);
        }
        x.push(clock(row.timestamp));
        y.push(Number.isFinite(raw) ? scale(raw) : null);
        previous = current;
      }
      return { x, y, single: group.length === 1 };
    });
  }
  function overlayValue(key, raw) {
    if (overlayScale !== "normalized") return raw;
    const stats = statistics?.stats?.find(s => s.field === key);
    return stats && stats.max > stats.min ? (raw - stats.min) / (stats.max - stats.min) * 100 : 0;
  }
  function makeTraces(key, index, merged) {
    const ink = channelColor(index), yaxis = merged || !index ? "y" : `y${index + 1}`;
    return lineGroups(series, key, merged ? (raw) => overlayValue(key, raw) : undefined).map(({ x, y, single }) => {
      // Split lanes get a faint area under the line; overlays stay line-only so traces remain readable.
      const area = !merged && !single && /^#[0-9a-f]{6}$/i.test(ink) ? { fill: "tozeroy", fillcolor: ink + "12" } : {};
      return { type: "scatter", visible: !merged || !hiddenSignals.has(key), name: name(key), legendgroup: key, mode: single ? "markers" : "lines", x, y, connectgaps: false, xaxis: "x", yaxis, ...area,
        line: { color: ink, width: 1.6, dash: index >= 4 ? "dash" : "solid" }, marker: { color: ink, size: 5 }, hoverinfo: "skip" };
    });
  }
  // Explicit lane ranges keep the shaded area from dragging every axis down to zero.
  function laneRange(key, limit) {
    let low = Infinity, high = -Infinity;
    for (const value of [...series.rows.map(row => row[key]), limit]) if (Number.isFinite(value)) { low = Math.min(low, value); high = Math.max(high, value); }
    if (low > high) return [0, 1];
    const margin = (high - low) * .1 || Math.max(Math.abs(high) * .05, .5);
    return [low - margin, high + margin];
  }
  function focusShapes() {
    const focus = focusedEvent ? [focusedEvent.start, focusedEvent.end] : focusedQuality ? [focusedQuality.focus_start, focusedQuality.focus_end] : null;
    return focus ? [{ type: "rect", xref: "x", yref: "paper", x0: clock(focus[0]), x1: clock(iso(time(focus[1]) + 1000)), y0: 0, y1: 1, fillcolor: color("--accent"), opacity: .10, line: { width: 0 }, layer: "below" }] : [];
  }
  function chartLayout(chart, merged) {
    const compact = chart.clientWidth < 600, count = fieldKeys.length;
    const normalized = merged && overlayScale === "normalized";
    const units = [...new Set(fieldKeys.map(unit))];
    const plotHeight = chart.clientHeight - AXIS_HEIGHT;
    const layout = {
      autosize: false, width: chart.clientWidth, height: chart.clientHeight,
      paper_bgcolor: color("--panel"), plot_bgcolor: color("--panel"),
      font: { family: '"Segoe UI", "Microsoft YaHei", sans-serif', size: 11, color: color("--muted") },
      margin: { l: AXIS_LEFT, r: AXIS_RIGHT, t: merged ? 8 : 0, b: AXIS_HEIGHT }, showlegend: false, hovermode: false, dragmode: false,
      xaxis: { type: "date", range: [clock(start), clock(end)], anchor: merged || count === 1 ? "y" : `y${count}`, nticks: compact ? 4 : 8, tickformat: time(end) - time(start) < 600000 ? "%H:%M:%S" : start.slice(0,10) === end.slice(0,10) ? "%H:%M" : "%m-%d %H:%M", showgrid: true, gridcolor: color("--plot-grid"), zeroline: false, fixedrange: true, showspikes: false },
      shapes: focusShapes(), annotations: [], transition: { duration: 0 },
    };
    if (merged) {
      layout.yaxis = { nticks: 6, gridcolor: color("--plot-grid"), zeroline: false, fixedrange: true, tickformat: ".4~g",
        ...(!normalized && units.length === 1 ? {title: {text: units[0], font:{size:12}, standoff:8}} : {}),
        ...(normalized ? {range: [-5,105], tickvals:[0,25,50,75,100], ticktext:["0%","25%","50%","75%","100%"], ticksuffix:"%"} : {}) };
      return layout;
    }
    // Lanes split the plot height evenly, so they line up with the rail's grid rows.
    const lane = plotHeight / count, strip = narrow.matches ? 58 : LANE_GAP;
    fieldKeys.forEach((key, index) => {
      const limit = focusedEvent?.field === key ? focusedEvent.limit : null;
      const top = plotHeight - index * lane - strip, bottom = plotHeight - (index + 1) * lane + (index === count - 1 ? 0 : LANE_GAP);
      layout[index ? `yaxis${index + 1}` : "yaxis"] = { domain: [bottom / plotHeight, top / plotHeight], anchor: "x", range: laneRange(key, limit), nticks: lane < 110 ? 3 : 5, gridcolor: color("--plot-grid"), zeroline: false, fixedrange: true, tickformat: ".4~g" };
      if (limit != null) layout.shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: index ? `y${index + 1}` : "y", y0: limit, y1: limit, line: { color: color("--accent"), width: 1, dash: "dash" } });
      if (!series.rows.some(row => Number.isFinite(row[key]))) layout.annotations.push({ xref: "paper", yref: "paper", x: .5, y: (bottom + top) / 2 / plotHeight, showarrow: false, text: say("这段时间没有有效记录", "No valid records in this range"), font: { size: 12, color: color("--muted") } });
    });
    return layout;
  }
  const plotConfig = { staticPlot: true, responsive: false };
  async function renderPlot() {
    const chart=$("plotCanvas");if(!chart)return;
    const job=(plotJobs.get(chart)||Promise.resolve()).catch(()=>{}).then(async()=>{
      if(tab!=="trends"||!series||document.querySelector('.data-workspace').hidden)return;
      await P2.plotly();
      if(tab!=="trends"||!series||!chart.isConnected||!chart.clientWidth||$("signalView").hidden||document.querySelector('.data-workspace').hidden)return;
      const hasAny=series.rows.some(row=>fieldKeys.some(key=>Number.isFinite(row[key])));
      $("chartEmpty").hidden=hasAny;
      const merged=plotMode==="overlay";
      await Plotly.react(chart,hasAny?fieldKeys.flatMap((key,index)=>makeTraces(key,index,merged)):[],chartLayout(chart,merged),plotConfig);
    });
    plotJobs.set(chart,job);
    try{await job;}finally{if(plotJobs.get(chart)===job)plotJobs.delete(chart);}
  }

  // One crosshair serves every lane: readings move into the rail, dots mark each curve.
  function restoreReadings() {
    document.querySelectorAll(".signal-card").forEach(card => {
      const stats = statistics?.stats?.find(s => s.field === card.dataset.signal);
      card.querySelector("[data-reading]").textContent = stats ? number(stats.mean, 2) : "—";
      card.querySelector("[data-reading-label]").textContent = say("均值", "Mean");
    });
    $("signalStack").classList.remove("is-reading");
  }
  function hideCursor() {
    const cursor = $("plotCursor");
    if (!cursor || cursor.hidden) return;
    cursor.hidden = true; restoreReadings();
  }
  function moveCursor(event) {
    const wrap = $("plotWrap"), cursor = $("plotCursor"), full = $("plotCanvas")?._fullLayout;
    if (!wrap || !full || !series?.rows.length) return;
    const box = wrap.getBoundingClientRect(), left = full.xaxis._offset, width = full.xaxis._length, px = event.clientX - box.left;
    const from = time(start), span = time(end) - from;
    if (px < left || px > left + width || span <= 0) return hideCursor();
    const at = from + (px - left) / width * span;
    series.times ||= series.rows.map(row => time(row.timestamp));
    series.wideGaps ||= (series.gaps || []).map(gap => [time(gap.start), time(gap.end)]).filter(([a, b]) => b - a > 5000);
    let low = 0, high = series.times.length - 1;
    while (low < high) { const middle = (low + high) >> 1; if (series.times[middle] < at) low = middle + 1; else high = middle; }
    if (low && at - series.times[low - 1] < series.times[low] - at) low--;
    const row = series.wideGaps.some(([a, b]) => a < at && at < b) ? null : series.rows[low];
    const stamp = row ? series.times[low] : at, x = left + (stamp - from) / span * width;
    const label = clock(iso(stamp));
    cursor.hidden = false;
    cursor.querySelector("i").style.left = `${x}px`;
    const chip = cursor.querySelector("time");
    chip.textContent = label; chip.style.left = `${Math.max(86, Math.min(x, box.width - 86))}px`;
    const merged = plotMode === "overlay", cards = document.querySelectorAll(".signal-card"), dots = cursor.querySelectorAll("b");
    $("signalStack").classList.add("is-reading");
    fieldKeys.forEach((key, index) => {
      const raw = row?.[key], valid = Number.isFinite(raw), axis = full[merged || !index ? "yaxis" : `yaxis${index + 1}`];
      cards[index].querySelector("[data-reading]").textContent = valid ? number(raw, 2) : "—";
      cards[index].querySelector("[data-reading]").title = valid ? String(raw) : "";
      cards[index].querySelector("[data-reading-label]").textContent = label;
      dots[index].hidden = !valid || (merged && hiddenSignals.has(key));
      if (valid) { dots[index].style.left = `${x}px`; dots[index].style.top = `${axis._offset + axis.d2p(merged ? overlayValue(key, raw) : raw)}px`; }
    });
  }

  function schedulePlot() {
    cancelAnimationFrame(renderFrame);
    renderFrame = requestAnimationFrame(() => renderPlot().catch(() => message(say("曲线暂时无法显示，请重试。", "The chart could not be displayed. Please retry."))));
  }

  function eventName(event) {
    const suffix = event.direction === "low" ? say("偏低", " below limit") : say("偏高", " above limit");
    if (event.field.startsWith("Weight_Hopper_")) return say(`料斗 ${event.field.slice(-1)} 余量不足`, `Hopper ${event.field.slice(-1)} low powder`);
    if (event.field.startsWith("Feedrate_")) return say(`${event.field.slice(-1)} 号料斗送料`, `Hopper ${event.field.slice(-1)} feed rate`) + suffix;
    if (event.field.startsWith("Press._Hopper_")) return say(`${event.field.slice(-1)} 号料斗压力`, `Hopper ${event.field.slice(-1)} pressure`) + suffix;
    return name(event.field) + suffix;
  }
  function renderRules() {
    if (!annotations) return;
    $("rulesList").innerHTML = annotations.rules.map(r => `<article class="source-rule"><header><h3>${esc(name(r.field))}</h3><span>${esc(r.source)}</span></header><p>${esc(r.note)}</p></article>`).join("") || `<p>${say("没有读取到数值标注规则", "No numerical annotation rules found")}</p>`;
    $("ruleScope").textContent = say(annotations.scope_note, "Active scope: Current > 100 A; a feeder is active when its feed rate is also > 1 g/min. Source notes are shown in their original language.");
  }
  function renderEvents() {
    if (!events) return;
    $("eventCount").textContent = `${number(events.total, 0)} ${say("个片段", "episodes")}`;
    const headers = [[say("发生时间", "Time")], [say("具体异常", "Exception")], [say("实测值", "Measured"), "numeric"], [say("片段均值", "Mean"), "numeric"], [say("标注条件", "Source condition")], [say("样本数", "Samples"), "numeric"]];
    let day = "";
    const rows = events.rows.map((event, index) => {
      const date = event.start.slice(0, 10), heading = date === day ? "" : `<tr class="event-day"><th colspan="6" scope="colgroup">${esc(date)}</th></tr>`;
      day = date;
      const name = eventName(event);
      return `${heading}<tr data-event-index="${index}"><td class="event-time">${esc(event.start.slice(11))} — ${esc(event.end.slice(event.end.slice(0,10) === date ? 11 : 0).replace("T", " "))}</td><td class="event-name"><button class="event-open" type="button" data-event-index="${index}" aria-label="${esc(say("查看曲线：", "View curve: ") + name)}"><svg class="event-direction" aria-hidden="true" viewBox="0 0 20 20"><path d="${event.direction === "low" ? "M10 4v12m-5-5 5 5 5-5" : "M10 16V4M5 9l5-5 5 5"}"/></svg><span>${esc(name)}</span></button></td><td class="event-value numeric">${eventRange(event)} <span class="value-unit">${esc(unit(event.field))}</span></td><td class="event-mean numeric">${number(event.mean)}</td><td class="event-condition">${esc(eventCondition(event))}<span class="event-basis">${esc(eventBasis(event))}</span></td><td class="numeric event-samples">${number(event.count,0)}</td></tr>`;
    }).join("");
    $("eventList").innerHTML = events.rows.length ? `<table class="events-table"><thead><tr>${headers.map(([text, kind]) => `<th scope="col"${kind ? ` class="${kind}"` : ""}>${text}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>` : `<div class="event-empty"><h3>${say("这段时间没有标注越界记录", "No annotated excursions in this range")}</h3></div>`;
    $("eventPage").textContent = `${number(events.total ? offset + 1 : 0, 0)}–${number(Math.min(offset + PAGE_SIZE, events.total), 0)} / ${number(events.total, 0)}`;
    $("eventsPrevious").disabled = offset === 0; $("eventsNext").disabled = offset + PAGE_SIZE >= events.total;
    $("eventPagination").hidden = events.total <= PAGE_SIZE;
    selectEvent(Math.min(selectedEvent, events.rows.length - 1));
  }
  const eventRange = (event) => event.min === event.max ? number(event.min) : `${number(event.min)}–${number(event.max)}`;
  const eventCondition = (event) => `${event.direction === "low" ? "<" : ">"} ${number(event.limit)} ${unit(event.field)}`;
  const eventBasis = (event) => event.basis === "product_mean" ? say("单件喷涂均值", "Per-product mean") : say("粉末余量", "Remaining powder");
  function eventWindow(event) {
    const padding = Math.max(60000, Math.min(300000, (time(event.end) - time(event.start)) * .2));
    return [iso(Math.max(time(overview.start), time(event.start) - padding)), iso(Math.min(time(overview.end), time(event.end) + padding))];
  }
  function selectEvent(index) {
    selectedEvent = Math.max(0, index);
    const event = events?.rows[selectedEvent];
    $("eventList").querySelectorAll("tr[data-event-index]").forEach(row => row.classList.toggle("is-selected", Number(row.dataset.eventIndex) === selectedEvent));
    $("eventDetail").hidden = !event;
    if (!event) return;
    const seconds = (time(event.end) - time(event.start)) / 1000 + 1;
    $("eventDetailKind").textContent = event.direction === "low" ? say("低于下限", "Below limit") : say("高于上限", "Above limit");
    $("eventDetailName").textContent = eventName(event);
    $("eventDetailTime").textContent = `${clock(event.start)} — ${clock(event.end).slice(event.end.slice(0,10) === event.start.slice(0,10) ? 11 : 0)} · ${seconds >= 120 ? `${number(seconds / 60, 1)} ${say("分钟", "min")}` : `${number(seconds, 0)} ${say("秒", "s")}`}`;
    const file = String(event.start_file || "").split("/").pop();
    $("eventFacts").innerHTML = [[say("实测值", "Measured"), `${eventRange(event)} ${unit(event.field)}`], [say("片段均值", "Mean"), `${number(event.mean)} ${unit(event.field)}`], [say("标注条件", "Source condition"), `${eventCondition(event)} · ${eventBasis(event)}`], [say("样本数", "Samples"), number(event.count, 0)], [say("规则来源", "Rule source"), event.source], [say("起始记录", "First record"), file ? `${file} · ${say("第", "row ")} ${number(event.start_row, 0)}${say(" 行", "")}` : "—"]].map(([label, value]) => `<div><dt>${esc(label)}</dt><dd title="${esc(value)}">${esc(value)}</dd></div>`).join("");
    if (wideEvents.matches) preview?.event === event ? drawPreview() : loadPreview(event);
  }
  async function loadPreview(event) {
    const [a,b]=eventWindow(event),key=JSON.stringify([a,b,event.field,overview.end]);
    const cached=previewCache.get(key);
    if(cached){previewToken++;previewController?.abort();activePreviewKey=null;preview={...cached,event};drawPreview();return;}
    if(activePreviewKey===key)return;
    const token = ++previewToken; previewController?.abort(); previewController = new AbortController();
    activePreviewKey=key;
    preview = null; window.Plotly?.purge($("eventPreview")); $("eventPreview").dataset.state = "loading";
    try {
      const data = await query("/api/real/series", { start: a, end: b, fields: event.field, scope: "all", points: 600 }, previewController.signal);
      if (token !== previewToken) return;
      preview = { event, data, start: a, end: b };
      previewCache.set(key,preview);if(previewCache.size>8)previewCache.delete(previewCache.keys().next().value);
      drawPreview();
    } catch (error) {
      if (error.name !== "AbortError" && token === previewToken) $("eventPreview").dataset.state = "error";
    }finally{if(token===previewToken)activePreviewKey=null;}
  }
  function drawPreview() {
    const host = $("eventPreview");
    if(tab!=='anomalies'||document.querySelector('.data-workspace').hidden)return;
    if (!window.Plotly) return void P2.plotly().then(drawPreview, P2.fail);
    if (!preview || !host.clientWidth || !host.clientHeight) return;
    host.dataset.state = "ready";
    const { event, data, start: a, end: b } = preview, ink = color("--chart-2");
    let low = event.limit, high = event.limit;
    for (const row of data.rows) if (Number.isFinite(row[event.field])) { low = Math.min(low, row[event.field]); high = Math.max(high, row[event.field]); }
    const margin = (high - low) * .1 || 1;
    Plotly.react(host, lineGroups(data, event.field).map(({ x, y, single }) => ({ type: "scatter", mode: single ? "markers" : "lines", x, y, connectgaps: false, line: { color: ink, width: 1.6 }, marker: { color: ink, size: 5 }, hoverinfo: "skip" })), {
      autosize: false, width: host.clientWidth, height: host.clientHeight, paper_bgcolor: color("--panel-3"), plot_bgcolor: color("--panel-3"),
      font: { family: '"Segoe UI", "Microsoft YaHei", sans-serif', size: 11, color: color("--muted") }, margin: { l: 42, r: 12, t: 10, b: 24 }, showlegend: false, hovermode: false,
      xaxis: { type: "date", range: [clock(a), clock(b)], nticks: 4, tickformat: time(b) - time(a) < 600000 ? "%H:%M:%S" : "%H:%M", showgrid: false, zeroline: false, fixedrange: true },
      yaxis: { range: [low - margin, high + margin], nticks: 4, gridcolor: color("--plot-grid"), zeroline: false, fixedrange: true, tickformat: ".4~g" },
      shapes: [{ type: "rect", xref: "x", yref: "paper", x0: clock(event.start), x1: clock(iso(time(event.end) + 1000)), y0: 0, y1: 1, fillcolor: color("--accent"), opacity: .12, line: { width: 0 }, layer: "below" }, { type: "line", xref: "paper", x0: 0, x1: 1, y0: event.limit, y1: event.limit, line: { color: color("--accent"), width: 1, dash: "dash" } }],
    }, plotConfig);
  }

  async function openEvent(index) {
    const event = events?.rows[index];
    if (!event || !field(event.field)) return;
    const previous = { start, end, eventField, kind: $("eventKind").value, offset, scroll: $("eventList").scrollTop, index, fieldKeys: [...fieldKeys], hiddenSignals: [...hiddenSignals] };
    if (!setRange(...eventWindow(event))) return;
    eventReturn = previous;
    focusedEvent = event;
    fieldKeys = [event.field]; draftFields = new Set(fieldKeys); hiddenSignals.clear();
    await show("trends");
    if (focusedEvent === event) $("backToEvents").focus({preventScroll:true});
  }
  async function returnToEvents() {
    const previous = eventReturn;
    if (!previous) return;
    focusedEvent = null; eventReturn = null;
    setRange(previous.start, previous.end);
    eventField = previous.eventField; $("eventKind").value = previous.kind; offset = previous.offset; selectedEvent = previous.index;
    fieldKeys = previous.fieldKeys; draftFields = new Set(fieldKeys);
    hiddenSignals.clear(); previous.hiddenSignals.forEach(key => hiddenSignals.add(key));
    await show("anomalies", true);
    if (tab === "anomalies") {
      $("eventList").scrollTop = previous.scroll;
      $("eventList").querySelector(`button[data-event-index="${previous.index}"]`)?.focus({preventScroll:true});
    }
  }

  function message(text) { $("queryMessage").hidden = !text; $("queryText").textContent = text; }
  async function openQualityEvent(record, source) {
    const previous = { ...source, qualityOffset: source.offset, tab, fieldKeys: [...fieldKeys], eventField, offset, kind: $("eventKind").value };
    const a = time(record.focus_start), b = time(record.focus_end);
    if (!setRange(iso(a - 60000), iso(b + 60000))) return;
    qualityReturn = previous; focusedQuality = record; focusedEvent = eventReturn = null;
    if (record.category === "invalid" && field(record.field)) fieldKeys = [record.field];
    else if (record.category === "zero") fieldKeys = ["Voltage", "Current", "Power"];
    draftFields = new Set(fieldKeys); hiddenSignals.clear();
    await show("trends");
    $("backToEvents").focus({ preventScroll: true });
  }
  async function returnFromQuality() {
    const previous = qualityReturn;
    if (!previous || !setRange(previous.start, previous.end)) return;
    focusedQuality = qualityReturn = null;
    fieldKeys = previous.fieldKeys; draftFields = new Set(fieldKeys); hiddenSignals.clear();
    eventField = previous.eventField; offset = previous.offset; $("eventKind").value = previous.kind;
    await show(previous.tab, true);
    await quality.load(start, end, { category: previous.category, offset: previous.qualityOffset });
    quality.open();
  }
  function busy(value,background=false) {
    queryBusy=value;const lock=rangePending||(value&&!background);value=value||rangePending;
    document.querySelectorAll('[data-range-seconds],#followLatest,#siteRecordsOpen').forEach(b=>b.disabled=lock);
    $("dataBoard").setAttribute("aria-busy", String(value)); $("refreshData").disabled = lock;
    $("refreshData").textContent = value ? say("读取中", "Loading") : say("刷新", "Refresh");
  }
  function save() { try { sessionStorage.setItem("phase2SimpleDataView", JSON.stringify({ start, end, fieldKeys, tab, plotMode, overlayScale, overlayScaleManual, duration: $("windowDuration").value })); } catch {} }
  const queryKey=()=>JSON.stringify([tab,start,end,tab==='trends'?fieldKeys:[eventField,$('eventKind').value,offset]]);
  async function load({background=false,reuse=false}={}) {
    if (!overview) return;
    const key=queryKey(),cached=viewCache.get(key);
    if(reuse&&queryBusy&&key===activeQueryKey)return;
    if(!reuse||P2RealQuality.getState()?.start!==start||P2RealQuality.getState()?.end!==end||P2RealQuality.getState()?.status!=='ready')quality.load(start, end);
    if(reuse&&cached&&cached.watermark===overview.end){
      // A tab switch keeps the same queried window. Restore it before any network work.
      revision++;controller?.abort();activeQueryKey=null;
      ({series,statistics,events}=cached);message('');busy(false);renderLabels();
      if(tab==='trends'){renderLanes();schedulePlot();if($('plotCanvas'))$('plotCanvas').style.visibility='';}
      else renderEvents();
      save();return;
    }
    const token = ++revision; controller?.abort(); controller = new AbortController(); const signal = controller.signal;
    activeQueryKey=key;
    message(""); busy(true,background); renderLabels();
    // Do not retain old results under a different parameter or date label.
    if(!background){series = statistics = events = null;renderLanes();if($("plotCanvas"))$("plotCanvas").style.visibility='hidden';}
    $("chartEmpty").hidden = true;
    $("eventList").replaceChildren(); $("eventCount").textContent = ""; $("eventPagination").hidden = true; $("eventDetail").hidden = true;
    previewController?.abort();previewToken++;activePreviewKey=null;preview = null;if(!reuse)previewCache.clear();
    try {
      if (tab === "trends") {
        const params = { start, end, fields: fieldKeys.join(","), scope: "all" };
        const result = await Promise.all([query("/api/real/series", { ...params, points: 1800 }, signal), query("/api/real/analysis", params, signal)]);
        if (token !== revision) return;
        [series, statistics] = result; renderLanes(); await renderPlot();if($("plotCanvas"))$("plotCanvas").style.visibility='';
      } else {
        const result = await query("/api/real/annotated-events", { start, end, field: eventField, direction: $("eventKind").value, offset, limit: PAGE_SIZE }, signal);
        if (token !== revision) return;
        events = result; renderEvents();
      }
      if (token === revision) {
        viewCache.delete(key);viewCache.set(key,{series,statistics,events,watermark:overview.end});
        if(viewCache.size>8)viewCache.delete(viewCache.keys().next().value);
        save();
      }
    } catch (error) {
      if (error.name !== "AbortError" && token === revision) message(say("数据读取失败，请重试。", "Could not load data. Please retry."));
    } finally { if (token === revision) {activeQueryKey=null;busy(false);} }
  }
  function setRange(nextStart, nextEnd) {
    const minimum = time(overview.start), maximum = time(overview.end);
    const a = Math.max(minimum, Math.min(maximum, time(nextStart))), b = Math.max(a, Math.min(maximum, time(nextEnd)));
    if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
    if (start !== iso(a) || end !== iso(b)) { focusedEvent = null; eventReturn = null; focusedQuality = null; qualityReturn = null; }
    start = iso(a); end = iso(b); $("realStart").value = start;
    quality.setRange(start, end);
    following=false;
    const duration = String((b - a + 1000) / 1000), preset = ["600", "900", "3600", "28800", "86400", "604800"].includes(duration);
    rangeSeconds=(b-a+1000)/1000;
    $("customDuration").hidden = preset; $("windowDuration").value = preset ? duration : "custom";
    updateTimeline(); return true;
  }
  const timelineLabels = () => ({
    noRecords: say("无记录", "No records"), idle: say("未带电", "Idle"),
    weekdays: P2.lang() === "en" ? ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] : ["周日", "周一", "周二", "周三", "周四", "周五", "周六"],
    energized: (seconds) => `${say("带电", "Energized")} ${number(seconds / 60, 1)} ${say("分钟", "min")}`,
    exceedances: (count) => `${say("越界样本", "Threshold samples")} ${number(count, 0)}`,
    span: (hours) => `${number(hours, 1)} ${say("小时", "hours")}`,
  });
  function updateTimeline() {
    if (!timeline || !overview || !start) return;
    let a = overview.start, b = overview.end;
    if (timelineScope === "week") {
      const day = 86400000, first = time(overview.start), last = time(overview.end);
      const firstDay = Math.floor(first / day) * day, lastDay = Math.floor(last / day) * day;
      const left = Math.max(firstDay, Math.min(lastDay - 6 * day, Math.floor(time(start) / day) * day - 3 * day));
      a = iso(Math.max(first, left)); b = iso(Math.min(last, left + 7 * day - 1000));
    }
    $("datasetPeriod").textContent = `${a.slice(0,10)} — ${b.slice(0,10)}`;
    document.querySelectorAll("[data-timeline-scope]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.timelineScope === timelineScope)));
    timeline.setData(a, b, overview.hours); timeline.setRange(start, end);
  }
  function show(next, keepOffset = false) {
    if (next === "anomalies" && eventReturn) return returnToEvents();
    tab = next === "anomalies" ? "anomalies" : next === "cycles" ? "cycles" : "trends";
    requestedTab=tab;
    const isCycles = tab === "cycles";
    if ($("cyclesView")) $("cyclesView").hidden = !isCycles;
    if (isCycles) {
      $("indexStatus").hidden = true;
      $("realReady").hidden = true;
      $("dataQuality").hidden = true;
    } else {
      $("indexStatus").hidden = !!overview;
      $("realReady").hidden = !overview;
      $("dataQuality").hidden = !overview || document.querySelector('.data-workspace').hidden;
    }
    $("signalView").hidden = tab !== "trends"; $("eventsView").hidden = tab !== "anomalies";
    $("plotControls").hidden = tab !== "trends"; $("eventControls").hidden = tab !== "anomalies";
    document.querySelectorAll("[data-real-tab]").forEach((button) => { const active = !document.querySelector('.data-workspace').hidden && button.dataset.realTab === tab; button.classList.toggle("is-active", active); button.setAttribute("aria-current", active ? "page" : "false"); });
    if (isCycles) {
      try { sessionStorage.setItem('phase2DataTab', 'cycles'); } catch {}
      return window.P2GunCycles?.open();
    }
    if (overview) { renderFields(); return load({reuse:true}); }
    return ensureReady();
  }
  function select(key) {
    if (key !== "all" && !field(key)) return;
    if (tab === "trends") {
      if (key === "all") return;
      if (draftFields.has(key)) draftFields.delete(key); else if (draftFields.size < 6) draftFields.add(key);
      renderFields();
    } else {
      eventField = key; offset = 0; renderFields(); $("parameterDialog").close(); load();
    }
  }

  function move(direction) {
    const span = time(end) - time(start); let a = time(start) + direction * (span + 1000);
    a = Math.max(time(overview.start), Math.min(time(overview.end) - span, a));
    setRange(iso(a), iso(a + span)); offset = 0; load();
  }
  let pendingExplore=null;
  function explore(nextStart, nextEnd, keys = []) {
    if(!overview){
      pendingExplore={nextStart,nextEnd,keys};requestedTab='trends';
      window.dispatchEvent(new CustomEvent('phase2:real-view',{detail:{tab:'trends'}}));
      return ensureReady();
    }
    if(!setRange(nextStart,nextEnd))return;
    offset=0;
    const chosen = [...new Set(keys)].filter(field).slice(0, 6);
    if (chosen.length) { fieldKeys = chosen; draftFields = new Set(fieldKeys); hiddenSignals.clear(); }
    window.dispatchEvent(new CustomEvent("phase2:real-view",{detail:{tab:"trends"}}));
    return show("trends");
  }

  async function initialize() {
    clearTimeout(initialTimer); $("retryIndex").hidden = true;
    try {
      const status = await api("/api/real/status");
      if (!status.ready) {
        // Prefetched data may be a 503 from before the index became ready.
        if(window.__p2Early){delete window.__p2Early['/api/real/overview'];delete window.__p2Early['/api/real/annotation-rules'];}
        $("indexTitle").textContent = say("数据准备中", "Preparing data");
        $("indexMessage").textContent = status.state === "indexing" ? `${number(status.completed, 0)} / ${number(status.total, 0)}` : say("暂时没有可读取的实测数据。", "No measured data is available yet.");
        if (status.state === "indexing") initialTimer = setTimeout(initialize, 1500); else $("retryIndex").hidden = false;
        return;
      }
      [overview, annotations] = await Promise.all([api("/api/real/overview"), api("/api/real/annotation-rules")]);
      firstStart = (overview.hours.find((hour) => hour.feeder1_peak > 1) || overview.hours.find((hour) => hour.energized > 0))?.start || overview.start;
      setRange(firstStart, iso(time(firstStart) + 3599000));
      if(liveMode){setRange(iso(time(overview.end)-3599000),overview.end);following=true;}
      try {
        const saved = JSON.parse(sessionStorage.getItem("phase2SimpleDataView"));
        if (saved && Array.isArray(saved.fieldKeys) && saved.fieldKeys.length >= 1 && saved.fieldKeys.length <= 6 && saved.fieldKeys.every(field) && time(saved.start) >= time(overview.start) && time(saved.end) <= time(overview.end) && time(saved.start) <= time(saved.end)) {
          fieldKeys = [...new Set(saved.fieldKeys)]; draftFields = new Set(fieldKeys); setRange(saved.start, saved.end); tab = requestedTab||saved.tab; plotMode = saved.plotMode === "overlay" ? "overlay" : "split"; overlayScaleManual = saved.overlayScaleManual === true; overlayScale = saved.overlayScale === "raw" ? "raw" : "normalized";
        }
      } catch {}
      timeline ||= P2RealTimeline.create($("realTimeline"), {
        labels: timelineLabels,
        onSelect: (a, b) => { if (setRange(a, b)) { offset = 0; load(); } },
      });
      $("realStart").min = overview.start; $("realStart").max = overview.end;
      $("indexStatus").hidden = true; $("realReady").hidden = tab === "cycles"; $("dataQuality").hidden = tab === "cycles" || document.querySelector('.data-workspace').hidden; translate();
      if(pendingExplore){const pending=pendingExplore;pendingExplore=null;await explore(pending.nextStart,pending.nextEnd,pending.keys);return;}
      await show(requestedTab||new URLSearchParams(location.search).get("view")||sessionStorage.getItem('phase2DataTab')||tab);
    } catch {
      $("indexTitle").textContent = say("数据暂时无法读取", "Data is unavailable"); $("indexMessage").textContent = say("请重试连接。", "Please retry the connection."); $("retryIndex").hidden = false;
    }
  }
  function ensureReady(){
    if(overview)return Promise.resolve();
    return initialization ||= initialize().finally(()=>{initialization=null;});
  }
  $("rangeForm").addEventListener("submit", (event) => {
    event.preventDefault(); if (!$("rangeForm").reportValidity() || !overview) return;
    const input = time($("realStart").value); if (!Number.isFinite(input)) return;
    const span = $("windowDuration").value === "custom" ? time(end) - time(start) : Number($("windowDuration").value) * 1000 - 1000;
    setRange(iso(input), iso(input + span)); offset = 0; $("rangeDialog").close(); load();
  });
  $("parameterSearch").addEventListener("input", () => { if (overview) renderFields(); });
  $("parameterList").addEventListener("click", (event) => { const button = event.target.closest("[data-field]"); if (button) select(button.dataset.field); });
  $("parameterOpener").onclick = () => { draftFields = new Set(fieldKeys); $("parameterSearch").value = ""; renderFields(); $("parameterDialog").showModal(); $("parameterSearch").focus(); };
  $("rangeOpener").onclick = () => { setRange(start, end); $("rangeDialog").showModal(); };
  document.querySelectorAll("[data-close]").forEach((button) => button.onclick = () => $(button.dataset.close).close());
  document.querySelectorAll("dialog").forEach((dialog) => dialog.addEventListener("click", (event) => { const r = dialog.getBoundingClientRect(); if (event.target === dialog && (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom)) dialog.close(); }));
  document.querySelectorAll("[data-timeline-scope]").forEach((button) => button.onclick = () => { timelineScope = button.dataset.timelineScope; updateTimeline(); });
  $("realTimeline").addEventListener("keydown", (event) => { if (event.key === "ArrowLeft" || event.key === "ArrowRight") { event.preventDefault(); move(event.key === "ArrowLeft" ? -1 : 1); } });
  document.querySelectorAll("[data-real-tab]").forEach((button) => button.addEventListener("click", () => show(button.dataset.realTab)));
  $("previousRange").onclick = () => move(-1); $("nextRange").onclick = () => move(1);
  // Wide layouts preview in the side panel; narrow ones open the curve directly.
  $("eventList").addEventListener("click", (event) => {
    const row = event.target.closest("[data-event-index]");
    if (!row) return;
    if (wideEvents.matches) selectEvent(Number(row.dataset.eventIndex)); else openEvent(Number(row.dataset.eventIndex));
  });
  $("eventList").addEventListener("keydown", (event) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    const next = selectedEvent + (event.key === "ArrowDown" ? 1 : -1);
    if (!events?.rows[next]) return;
    event.preventDefault(); selectEvent(next);
    $("eventList").querySelector(`button[data-event-index="${next}"]`)?.focus();
  });
  $("openEventCurve").onclick = () => openEvent(selectedEvent);
  $("backToEvents").onclick = () => qualityReturn ? returnFromQuality() : returnToEvents();
  $("signalStack").addEventListener("click", (event) => {
    const button = event.target.closest("[data-legend-field]");
    if (!button) return;
    const key = button.dataset.legendField;
    if (hiddenSignals.has(key)) hiddenSignals.delete(key);
    else if (fieldKeys.filter(k => !hiddenSignals.has(k)).length > 1) hiddenSignals.add(key);
    button.setAttribute("aria-pressed", String(!hiddenSignals.has(key)));
    hideCursor(); schedulePlot();
  });
  $("signalStack").addEventListener("pointermove", (event) => { if (event.target.closest(".plot-wrap")) moveCursor(event); else hideCursor(); });
  let touchReading=false,keyboardIndex=0;
  $("signalStack").addEventListener("pointerdown",event=>{touchReading=event.pointerType!=="mouse";if(event.target.closest('.plot-wrap'))moveCursor(event);});
  $("signalStack").addEventListener("pointerleave",()=>{if(!touchReading)hideCursor();});
  $("signalStack").tabIndex=0;
  $("signalStack").addEventListener("keydown",event=>{
    if(event.key==='Escape'){hideCursor();return;}
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)||!series?.rows.length)return;
    const full=$("plotCanvas")?._fullLayout;if(!full)return;
    event.preventDefault();keyboardIndex=event.key==='Home'?0:event.key==='End'?series.rows.length-1:Math.max(0,Math.min(series.rows.length-1,keyboardIndex+(event.key==='ArrowLeft'?-1:1)));
    const x=(time(series.rows[keyboardIndex].timestamp)-time(start))/(time(end)-time(start))*full.xaxis._length;
    moveCursor({clientX:$("plotWrap").getBoundingClientRect().left+full.xaxis._offset+x});
  });
  $("eventKind").onchange = () => { offset = 0; selectedEvent = 0; load(); };
  $("eventsPrevious").onclick = () => { offset = Math.max(0, offset - PAGE_SIZE); selectedEvent = 0; load(); }; $("eventsNext").onclick = () => { offset += PAGE_SIZE; selectedEvent = 0; load(); };
  $("applyParameters").onclick = () => {
    if (!draftFields.size || draftFields.size > 6) return;
    focusedEvent = null; eventReturn = null; hiddenSignals.clear();
    fieldKeys = [...draftFields]; offset = 0; $("parameterDialog").close(); load();
  };
  document.querySelectorAll('[data-plot-mode]').forEach(button => button.onclick = () => {
    plotMode = button.dataset.plotMode; renderLanes(); schedulePlot(); save();
  });
  $("overlayScale").onchange = () => { overlayScale = $("overlayScale").value; overlayScaleManual = true; schedulePlot(); save(); };
  $("signalScroll").addEventListener('scroll', hideCursor, {passive:true});
  $("rulesOpener").onclick = () => { renderRules(); $("rulesDialog").showModal(); };

  $("firstRecorded").onclick = () => { $("windowDuration").value = "3600"; explore(firstStart, iso(time(firstStart) + 3599000)); };
  $("refreshData").onclick = () => overview ? load() : initialize(); $("retryQuery").onclick = load; $("retryIndex").onclick = initialize;
  document.addEventListener("click", (event) => { if (!$("dataMore").contains(event.target) || event.target.closest("button")) $("dataMore").open = false; });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape" && $("dataMore").open) { $("dataMore").open = false; $("dataMore").querySelector("summary").focus(); } });
  let previousSize = "";
  new ResizeObserver(([entry]) => { const size = `${Math.round(entry.contentRect.width)},${Math.round(entry.contentRect.height)}`; if (size !== previousSize) { previousSize = size; schedulePlot(); } }).observe($("signalScroll"));
  new ResizeObserver(() => { if (tab !== "anomalies" || !events?.rows.length || !wideEvents.matches) return; preview ? drawPreview() : selectEvent(selectedEvent); }).observe($("eventPreview"));
  narrow.addEventListener("change", schedulePlot);
  P2.bindPrefs(translate);
  async function refreshOverview(){
    if(!liveMode||overviewBusy||!overview||!P2.active()||document.querySelector('.data-workspace').hidden)return;
    overviewBusy=true;
    try{
      const next=await api('/api/real/overview');
      if(!next.end||time(next.end)<time(overview.end))return;
      const changed=next.end!==overview.end;overview=next;$("realStart").max=overview.end;
      if(changed&&following&&!document.querySelector('.data-workspace').hidden&&!$("recordsDrawer")?.open){
        const span=rangeSeconds;setRange(iso(time(overview.end)-(span-1)*1000),overview.end);following=true;await load({background:true});
      }else{updateTimeline();renderLabels();}
    }catch{}finally{overviewBusy=false;}
  }
  async function recent(seconds){
    if(rangePending)return;
    rangePending=true;following=false;busy(queryBusy);
    try{
      await refreshOverview();if(!overview)return;
      setRange(iso(time(overview.end)-(seconds-1)*1000),overview.end);following=liveMode;offset=0;await load();
    }finally{rangePending=false;busy(queryBusy);}
  }
  document.querySelectorAll('[data-range-seconds]').forEach(b=>b.onclick=()=>recent(Number(b.dataset.rangeSeconds)));
  $("followLatest").onclick=()=>{if(following){following=false;renderLabels();}else recent(rangeSeconds);};
  const dataAiAsk = $("dataAiAsk");
  if (dataAiAsk) {
    dataAiAsk.onclick = () => {
      const copilot = (window.top && window.top.P2VegaCopilot) || window.P2VegaCopilot;
      if (!copilot) return;
      copilot.open({
        page: "real-data",
        alert: false,
        data_view: { start, end, fields: [...fieldKeys].slice(0, 6) },
        summary: start && end ? `数据中心 · ${start.slice(0, 16).replace("T", " ")} ~ ${end.slice(5, 16).replace("T", " ")}` : "数据中心",
      });
    };
  }
  setInterval(refreshOverview,30000);
  window.P2RealData = { show(next){window.dispatchEvent(new CustomEvent('phase2:real-view',{detail:{tab:next}}));return show(next);}, explore,ensureReady,
    enableLive(){liveMode=true;}, refreshOverview, getState: () => ({ tab, start, end, following, rangeSeconds, overviewEnd:overview?.end, selected: [...fieldKeys], eventField, timelineScope, plotMode, overlayScale, focusedEvent, hiddenSignals: [...hiddenSignals], offset, sourceRows: series?.source_rows, busy: $("dataBoard").getAttribute("aria-busy") === "true" }) };
  if(document.documentElement.dataset.siteHistory!=='true')ensureReady();
})();
