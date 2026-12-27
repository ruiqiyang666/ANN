/* Quality checks belong to the selected instrument time range, never to a simulated device. */
(() => {
  "use strict";
  const say = (zh, en) => P2.lang() === "en" ? en : zh;
  const labels = () => ({ all: say("全部", "All"), invalid: say("无效值", "Invalid values"), zero: say("全零读数", "Zero readings"), gap: say("采集断档", "Recording gaps") });
  const num = n => Number(n).toLocaleString(P2.lang() === "en" ? "en-US" : "zh-CN");
  const hasIssues = s => !!s && s.invalid_values + s.zero_rows + s.gap_count > 0;
  function describe(s) {
    if (!s) return "";
    const parts = [];
    if (s.invalid_values) parts.push(say(`无效值 ${num(s.invalid_values)} 项`, `${num(s.invalid_values)} invalid values`));
    if (s.zero_rows) parts.push(say(`全零读数 ${num(s.zero_rows)} 条`, `${num(s.zero_rows)} zero readings`));
    if (s.gap_count) parts.push(say(`采集断档 ${num(s.gap_count)} 处`, `${num(s.gap_count)} recording gaps`));
    return parts.join(" · ") || (s.recorded_rows ? say("未发现数据质量问题", "No data quality issues found") : say("此时段无采集记录", "No records in this time range"));
  }
  function mount({ explore, fieldName }) {
    const host = document.getElementById("dataQuality");
    const el = (tag, cls, text) => {
      const node = document.createElement(tag);
      if (cls) node.className = cls;
      if (text !== undefined) node.textContent = text;
      return node;
    };
    host.innerHTML = '<button id="qualityOpen" class="quality-lead" type="button" aria-haspopup="dialog"><i aria-hidden="true"></i><strong id="qualityLabel"></strong><span id="qualityCoverage"></span></button><span id="qualitySummary" role="status"></span><div id="qualityCounts" class="quality-counts"></div>';
    const dialog = el("dialog", "quality-dialog");
    dialog.id = "qualityDialog";
    dialog.setAttribute("aria-labelledby", "qualityTitle");
    dialog.innerHTML = '<header class="dialog-heading"><h2 id="qualityTitle"></h2><span id="qualityRange" class="quality-range"></span><button id="qualityClose" class="dialog-close" type="button">×</button></header><nav id="qualityFilters" class="quality-filters"></nav><div id="qualityRows" class="quality-rows" aria-live="polite"></div><footer id="qualityPages" class="quality-pages"><button id="qualityPrevious" type="button">‹</button><span id="qualityPage"></span><button id="qualityNext" type="button">›</button></footer>';
    document.body.append(dialog);
    const $ = id => document.getElementById(id);
    const state = { status: "idle", start: "", end: "", category: "all", offset: 0, summary: null, total: 0, rows: [] };
    let revision = 0, controller;
    const pageSize = 20;
    const range = () => state.start ? `${state.start.replace("T", " ")} — ${state.end.replace("T", " ")}` : "";
    // The instrument logs once per second, so seconds in the range bound the recorded rows.
    function coverage() {
      if (!state.summary) return null;
      const seconds = Math.round((Date.parse(state.end + "Z") - Date.parse(state.start + "Z")) / 1000) + 1;
      return { seconds, ratio: Math.min(1, state.summary.recorded_rows / seconds) };
    }
    const percent = ratio => ratio >= 1 ? "100%" : `${(Math.floor(ratio * 1000) / 10).toFixed(1)}%`;
    function publish() {
      try { window.parent.dispatchEvent(new window.parent.Event("phase2:data-quality")); } catch {}
    }
    function openCategory(category) {
      state.category = category; state.offset = 0;
      load(state.start, state.end); open();
    }
    function renderCapsule(ready, failed) {
      const summary = ready ? state.summary : null, covered = coverage();
      const counts = summary ? [["invalid", say("无效值", "Invalid"), summary.invalid_values], ["zero", say("全零", "Zero"), summary.zero_rows], ["gap", say("断档", "Gaps"), summary.gap_count]].filter(item => item[2]) : [];
      $("qualityLabel").textContent = say("数据质量", "Data quality");
      $("qualityCoverage").replaceChildren();
      if (covered && summary.recorded_rows) $("qualityCoverage").append(say("覆盖", "Coverage"), el("b", "", percent(covered.ratio)));
      $("qualitySummary").textContent = failed ? say("检查失败", "Check failed") : !ready ? say("检查中…", "Checking…") : counts.length ? "" : summary.recorded_rows ? say("未发现问题", "No issues") : say("无采集记录", "No records");
      $("qualitySummary").setAttribute("aria-label", ready ? describe(summary) : $("qualitySummary").textContent);
      $("qualityCounts").replaceChildren(...counts.map(([category, label, count]) => {
        const button = el("button"); button.type = "button"; button.dataset.category = category;
        button.setAttribute("aria-haspopup", "dialog");
        button.append(el("span", "", label), el("b", "", num(count)));
        button.onclick = () => openCategory(category);
        return button;
      }));
      host.dataset.status = ready && hasIssues(summary) ? "review" : state.status;
      $("qualityOpen").disabled = !ready && !failed;
      $("qualityOpen").title = failed ? say("重试", "Retry") : say("查看数据质量", "View data quality");
    }
    function renderFilters(ready) {
      const summary = ready ? state.summary : null, covered = coverage(), names = labels();
      const value = key => summary ? num(summary[{ invalid: "invalid_values", zero: "zero_rows", gap: "gap_count" }[key]]) : "—";
      const units = { invalid: say("项", "values"), zero: say("条", "rows"), gap: say("处", "gaps") };
      $("qualityFilters").ariaLabel = say("筛选质量记录", "Filter quality records");
      $("qualityFilters").replaceChildren();
      for (const key of Object.keys(names)) {
        const tile = el("button", "quality-tile");
        tile.type = "button"; tile.dataset.category = key;
        tile.setAttribute("aria-pressed", String(key === state.category));
        tile.disabled = !ready;
        const figure = el("strong", "", key === "all" ? (summary && covered ? percent(covered.ratio) : "—") : value(key));
        if (key !== "all") figure.append(el("small", "", units[key]));
        tile.dataset.level = key !== "all" && summary && value(key) !== "0" ? "review" : "clear";
        tile.append(el("span", "", key === "all" ? say("记录覆盖", "Coverage") : names[key]), figure);
        if (key === "all") {
          const meter = el("i", "quality-meter"), fill = el("b");
          fill.style.width = `${(covered?.ratio || 0) * 100}%`;
          meter.append(fill); tile.append(meter);
          tile.title = summary && covered ? say(`${num(summary.recorded_rows)} / ${num(covered.seconds)} 秒有记录`, `${num(summary.recorded_rows)} of ${num(covered.seconds)} seconds recorded`) : "";
        }
        tile.onclick = () => { state.category = key; state.offset = 0; load(state.start, state.end); };
        $("qualityFilters").append(tile);
      }
    }
    function render() {
      const ready = state.status === "ready", failed = state.status === "error";
      const text = ready ? describe(state.summary) : failed ? say("检查失败", "Check failed") : say("检查中…", "Checking…");
      renderCapsule(ready, failed);
      $("qualityTitle").textContent = say("数据质量", "Data quality");
      $("qualityClose").ariaLabel = say("关闭数据质量", "Close data quality");
      $("qualityRange").textContent = range();
      renderFilters(ready);
      const rows = $("qualityRows"); rows.replaceChildren();
      if (!ready) {
        rows.append(el("p", "quality-empty", failed ? say("数据质量暂时无法读取。", "Data quality is unavailable.") : text));
        if (failed) {
          const retry = el("button", "", say("重试", "Retry")); retry.type = "button";
          retry.onclick = () => load(state.start, state.end); rows.append(retry);
        }
      } else if (!state.rows.length) {
        rows.append(el("p", "quality-empty", state.summary.recorded_rows ? say("此类别没有质量记录", "No issues in this category") : say("此时段无采集记录", "No records in this time range")));
      } else for (const record of state.rows) {
        const row = el("article", "quality-record");
        row.dataset.category = record.category;
        const heading = el("div", "quality-record-heading");
        heading.append(el("h3", "", labels()[record.category]));
        const count = record.category === "gap"
          ? say(`缺失 ${num(record.missing_in_range)} 秒`, `${num(record.missing_in_range)} seconds missing`)
          : record.category === "invalid" ? fieldName(record.field) : say(`${num(record.count)} 条样本`, `${num(record.count)} samples`);
        heading.append(el("span", "", count)); row.append(heading);
        const body = el("div", "quality-record-body");
        const from = record.focus_start.replace("T", " ");
        const to = record.focus_end.replace("T", " ");
        body.append(el("p", "quality-record-time", from === to ? from : `${from} — ${to.slice(from.slice(0, 10) === to.slice(0, 10) ? 11 : 0)}`));
        if (record.category === "invalid") body.append(el("p", "quality-value", String(record.detail).slice(0, 200)));
        if (record.category === "zero") body.append(el("p", "quality-value", say("电流、功率、电压、水流、进出水温、氧气", "Current, power, voltage, water flow, inlet/outlet temperature, oxygen")));
        const file = el("p", "quality-file", String(record.file).split("/").pop()); file.title = record.file;
        body.append(file); row.append(body);
        const open = el("button", "quality-explore", say("查看时段 →", "View time range →")); open.type = "button";
        open.onclick = () => {
          if (state.status !== "ready") return;
          const source = { start: state.start, end: state.end, category: state.category, offset: state.offset };
          dialog.close(); explore(record, source);
        };
        row.append(open); rows.append(row);
      }
      $("qualityPages").hidden = !ready || state.total <= pageSize;
      $("qualityPage").textContent = `${state.total ? state.offset + 1 : 0}–${Math.min(state.offset + pageSize, state.total)} / ${num(state.total)}`;
      $("qualityPrevious").disabled = !ready || state.offset === 0;
      $("qualityNext").disabled = !ready || state.offset + pageSize >= state.total;
      $("qualityPrevious").ariaLabel = say("上一页", "Previous page");
      $("qualityNext").ariaLabel = say("下一页", "Next page");
      publish();
    }
    function setRange(start, end) {
      if (state.start === start && state.end === end) return;
      revision++; controller?.abort();
      Object.assign(state, { start, end, category: "all", offset: 0, status: "loading", summary: null, rows: [], total: 0 });
      render();
    }
    async function load(start, end, options = {}) {
      setRange(start, end);
      if (options.category && Object.hasOwn(labels(), options.category)) state.category = options.category;
      if (Number.isInteger(options.offset) && options.offset >= 0) state.offset = options.offset;
      const token = ++revision; controller?.abort(); controller = new AbortController();
      Object.assign(state, { status: "loading", summary: null, rows: [] }); render();
      try {
        const params = new URLSearchParams({ start, end, category: state.category, offset: state.offset, limit: pageSize });
        const result = await P2.api("/api/real/data-quality?" + params, { signal: controller.signal });
        if (token !== revision) return;
        if (result.start !== start || result.end !== end || !Array.isArray(result.rows) || !["recorded_rows", "invalid_values", "zero_rows", "gap_count"].every(k => Number.isInteger(result.summary?.[k]) && result.summary[k] >= 0)) throw Error("Invalid quality response");
        Object.assign(state, { status: "ready", summary: result.summary, rows: result.rows, total: result.total });
      } catch (error) {
        if (token !== revision || error.name === "AbortError") return;
        Object.assign(state, { status: "error", summary: null, rows: [], total: 0 });
      }
      if (token === revision) render();
    }
    function open() { render(); if (!dialog.open) dialog.showModal(); publish(); }
    dialog.addEventListener("close", publish);
    $("qualityOpen").onclick = () => state.status === "error" ? load(state.start, state.end) : open();
    $("qualityClose").onclick = () => dialog.close();
    $("qualityPrevious").onclick = () => { state.offset = Math.max(0, state.offset - pageSize); load(state.start, state.end); };
    $("qualityNext").onclick = () => { state.offset += pageSize; load(state.start, state.end); };
    addEventListener("pagehide", () => { revision++; controller?.abort(); });
    const getState = () => ({ status: state.status, start: state.start, end: state.end, summary: state.summary && { ...state.summary }, text: describe(state.summary), range: range(), hasIssues: state.status === "ready" && hasIssues(state.summary), dialogOpen: dialog.open });
    Object.assign(window.P2RealQuality, { getState, open });
    render();
    return { setRange, load, open, render };
  }
  window.P2RealQuality = { mount };
})();
