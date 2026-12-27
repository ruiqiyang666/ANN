/* Data centre over the plant history (served from the local index, /api/site/*).

   Four views: overview, trends with the notifications behind them, data quality, sources and
   export. Readings arrive when a value changes (OPC UA), so a line is drawn as steps, a value
   is held until the next notification, and nothing is interpolated. Where the collector itself
   was silent the line is broken: what the value was in that time is not known. */
(() => {
  "use strict";
  const { $, fmt, escape: e } = P2;
  const say = (zh, en) => P2.say(zh, en);
  const sheet = () => $("sdSheet");
  const paint = (html) => P2StableDOM(sheet(), html);
  const MINUTE = 60_000, HOUR = 3_600_000, DAY = 24 * HOUR;
  const PRESETS = [["15m", 15 * MINUTE, "15 分钟", "15 min"], ["1h", HOUR, "1 小时", "1 h"], ["8h", 8 * HOUR, "8 小时", "8 h"],
    ["24h", DAY, "24 小时", "24 h"], ["7d", 7 * DAY, "7 天", "7 d"]];
  const TABS = [["overview", "总览", "Overview"], ["trends", "趋势与明细", "Trends"], ["quality", "数据质量", "Quality"], ["sources", "来源与导出", "Sources"]];
  const GROUP_EN = { "气体": "Gas", "电气": "Electrical", "冷却": "Cooling", "料斗 1": "Hopper 1", "料斗 2": "Hopper 2", "环境 / 转台": "Environment / stations", "辅助读数": "Auxiliary" };
  const DEFAULT_KEYS = ["Voltage", "Current", "Feedrate_2", "Press._Hopper_2"];
  const s = { tab: "overview", zone: "Asia/Shanghai", status: null, overview: null, tags: [], picked: [], preset: "1h", custom: null, end: null,
    series: null, rows: [], next: null, total: null, notGood: false, quality: null, sources: null, loading: 0, error: "" };

  // ---- text ---------------------------------------------------------------------------------
  let clock = null, clockZone = null, pendingContext = null;
  function setContext(state){
    if(!state?.start)return;pendingContext=state;if(!s.tags.length)return;
    s.custom=[Date.parse(state.start+'+08:00'),Date.parse(state.end+'+08:00')+1000];s.end=null;
    const ids=s.tags.filter(t=>state.selected.includes(t.key)).map(t=>t.tag_id);if(ids.length)s.picked=ids;pendingContext=null;
  }
  const local = (ms) => {
    if (clockZone !== s.zone) { clock = new Intl.DateTimeFormat("sv-SE", { timeZone: s.zone, year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" }); clockZone = s.zone; }
    return clock.format(ms);
  };
  const stamp = (ms, fine) => (ms == null ? "—" : local(ms) + (fine ? "." + String(ms % 1000).padStart(3, "0") : ""));
  const brief = (ms) => (ms == null ? "—" : local(ms).slice(5, 16));
  const int = (v) => (v == null ? "—" : fmt(v, 0));
  const ago = (ms) => {
    if (ms == null) return "—";
    const sec = Math.max(0, Math.round(ms / 1000));
    if (sec < 90) return say(`${sec} 秒前`, `${sec} s ago`);
    if (sec < 5400) return say(`${Math.round(sec / 60)} 分钟前`, `${Math.round(sec / 60)} min ago`);
    if (sec < 172800) return say(`${fmt(sec / 3600, 1)} 小时前`, `${fmt(sec / 3600, 1)} h ago`);
    return say(`${Math.round(sec / 86400)} 天前`, `${Math.round(sec / 86400)} d ago`);
  };
  const length = (ms) => (ms == null ? "—" : ms < 2 * HOUR ? say(`${Math.round(ms / MINUTE)} 分钟`, `${Math.round(ms / MINUTE)} min`)
    : ms < 3 * DAY ? say(`${fmt(ms / HOUR, 1)} 小时`, `${fmt(ms / HOUR, 1)} h`) : say(`${fmt(ms / DAY, 1)} 天`, `${fmt(ms / DAY, 1)} d`));
  const lag = (ms) => (ms == null ? "—" : ms < 0 ? say("时钟偏差", "Clock offset") : Math.abs(ms) < 1000 ? `${ms} ms` : `${fmt(ms / 1000, 1)} s`);
  const tagName = (t) => (P2.lang() === "en" ? t.name : t.display_name);
  const group = (g) => (P2.lang() === "en" ? GROUP_EN[g] || g : g);
  const number = (v) => P2Display.number(v, 2);
  const value = (v, tag) => (v == null ? "—" : typeof v === "number" ? P2Display.number(v, ['Ingitions','Ignitions','Gun_ID.LEN'].includes(tag?.name) ? 0 : 2) : typeof v === "string" ? v : JSON.stringify(v));
  const QUALITY = { good: ["正常", "Good"], uncertain: ["存疑", "Uncertain"], bad: ["质量异常", "Bad quality"], unknown: ["质量未知", "Unknown quality"] };
  const qualityChip = (q) => (q === "good" || q == null ? "" : `<span class="ds-chip ds-chip--sm" data-tone="${q === "bad" ? "alarm" : "warn"}">${e(say(...(QUALITY[q] || QUALITY.unknown)))}</span>`);
  const tag = (id) => s.tags.find((t) => t.tag_id === id);
  const kpi = (label, big, sub) => `<div class="wb-kpi"><span>${e(label)}</span><strong>${big}</strong><em>${e(sub)}</em></div>`;
  const card = (cls, title, sub, body) => `<section class="wb-card ${cls}"><header><h3>${e(title)}</h3>${sub ? `<span class="wb-sub">${sub}</span>` : ""}</header>${body}</section>`;
  const table = (heads, rows, empty) => rows.length ? `<div class="wb-scroll"><table class="wb-table"><thead><tr>${heads.map(([h, text]) =>
    `<th${text ? ' class="text"' : ""} scope="col">${e(h)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>` : `<p class="sd-empty">${e(empty)}</p>`;
  const td = (v, cls = "") => `<td${cls ? ` class="${cls}"` : ""}>${v}</td>`;

  // ---- state of the two sides -----------------------------------------------------------------
  function syncWord(st) {
    const sync = st.sync, behind = st.index.behind;
    return ({
      "本地历史快照": [say("本地历史快照", "Local snapshot"), "info"],
      caught_up: [say("已同步", "In sync"), "ok"],
      behind: [say(`同步中 · 落后 ${int(behind)} 条`, `Syncing · ${int(behind)} behind`), "info"],
      starting: [say("正在连接", "Connecting"), "info"],
      unreachable: [say("历史接口不可达", "History API unreachable"), "warn"],
      unauthorized: [say("凭据或白名单被拒", "Key or allow-list refused"), "alarm"],
      conflict: [say("入库冲突 · 已暂停", "Conflict · paused"), "alarm"],
      regressed: [say("源库编号回退 · 已暂停", "Source ids restarted · paused"), "alarm"],
      error: [say("同步出错", "Sync error"), "alarm"],
    })[sync.status] || [sync.status, "info"];
  }
  function chip() {
    const node = $("sdState");
    if (!s.status) { node.hidden = true; return; }
    const [word, tone] = syncWord(s.status);
    node.hidden = false;
    if(s.error){node.dataset.tone='warn';node.textContent=say('更新中断 · 保留上次数据','Update interrupted · last known data');node.title=s.error;return;}
    node.dataset.tone = tone;
    node.textContent = s.status.freshness_ms == null ? word : `${word} · ${say("最新索引通知", "latest indexed notification")} ${ago(s.status.freshness_ms)}`;
    node.title = s.status.sync.detail || "";
  }

  // ---- overview -------------------------------------------------------------------------------
  function summaryValues(o){
    const ix=o.index,col=o.collector,[word]=syncWord(o);
    return [
      [say('已索引通知','Indexed notifications'),int(ix.events),ix.first_ms==null?say('尚无记录','nothing yet'):`${brief(ix.first_ms)} — ${brief(ix.last_ms)} · ${length(ix.last_ms-ix.first_ms)}`],
      [say('历史同步','History sync'),word.split(' · ')[0],say(`水位 ${int(ix.committed_history_id)} / ${int(ix.source_max_id)}`,`watermark ${int(ix.committed_history_id)} / ${int(ix.source_max_id)}`)],
      [say('最新索引通知','Latest indexed notification'),s.error?say('更新中断','Update interrupted'):ago(o.freshness_ms),stamp(ix.last_ms)],
      [say('现场采集','Live collector'),!col?'—':col.connected?say('已连接','Connected'):say('未连接','Offline'),!col?say('本机未启用现场模式','live mode is off on this host'):say('采集服务 8765','collector service 8765')]
    ];
  }
  function updateSummary(){
    chip();
    if(s.tab!=='overview'||!s.status)return;
    const nodes=sheet().querySelectorAll('#sdKpis .wb-kpi');
    summaryValues(s.status).forEach((row,i)=>row.forEach((text,j)=>{
      const node=nodes[i]?.children[j];if(!node||node.textContent===text)return;
      if(i===0&&j===1&&window.DS?.countNumber)DS.countNumber(node,text);else node.textContent=text;
    }));
  }
  const visible=()=>P2.active()&&(!document.documentElement.dataset.siteEmbedded||parent.P2?.active());
  let summaryBusy=false,summaryTimer=null,detailTimer=null,closed=false;
  let statusRequest=null,seedUsed=false;
  const loadedAt=new Map();
  async function fetchOverview(){
    if(!seedUsed&&document.documentElement.dataset.siteEmbedded&&parent.P2SiteNavigation?.seed){seedUsed=true;return parent.P2SiteNavigation.seed();}
    return P2.api('/api/site/overview');
  }
  function fetchStatus(){
    if(!statusRequest)statusRequest=P2.api('/api/site/status').finally(()=>{statusRequest=null;});
    return statusRequest;
  }
  async function refreshSummary(){
    const started=performance.now();
    try{
      if(!visible()||summaryBusy||closed)return;
      summaryBusy=true;
      const status=await fetchStatus();
      if(!s.status||status.now_ms>=s.status.now_ms){s.status=status;s.zone=status.zone;}
      s.error='';updateSummary();
    }catch(cause){s.error=cause.message;updateSummary();const counter=sheet().querySelector('[data-ds-number]');if(counter)window.DS?.finishCount(counter);}
    finally{summaryBusy=false;if(!closed){clearTimeout(summaryTimer);summaryTimer=setTimeout(refreshSummary,Math.max(100,1000-(performance.now()-started)));}}
  }
  function overview() {
    const o = s.overview;
    if (!o) return skeleton();
    const latest=s.status&&s.status.now_ms>=o.now_ms?s.status:o;
    const kpis=summaryValues(latest).map(([label,big,sub],i)=>i===0?kpi(label,e(big),sub).replace('<strong>','<strong data-ds-number="count">'):kpi(label,e(big),sub));
    const groups = [];
    for (const t of o.tags) { let g = groups.find((x) => x.name === t.group); if (!g) groups.push(g = { name: t.group, tags: [] }); g.tags.push(t); }
    const tile = (t) => `<button class="sd-tag${t.last_quality && t.last_quality !== "good" ? " is-flag" : ""}${typeof t.last_value === "string" ? " is-text" : ""}" data-open-tag="${t.tag_id}" title="${e([tagName(t), t.last_value, t.unit, stamp(t.last_ms), s.zone].filter(Boolean).join(' · '))}" type="button">
      <span>${e(tagName(t))}</span><strong>${e(value(t.last_value,t))}${typeof t.last_value === "string" ? "" : `<small title="${e(t.unit || "")}">${e((t.unit || "").split(/[（(]/)[0].trim())}</small>`}</strong><em>${e(ago(t.quiet_ms))}${qualityChip(t.last_quality)}</em></button>`;
    paint(`<div class="wb-page">
      <section class="wb-card wb-hero sd-kpis" id="sdKpis"><div class="wb-kpis">${kpis.join("")}</div></section>
      ${card("c12", say("通知数 · 按小时", "Notifications per hour"), e(say(`近 7 天 · ${o.zone}`, `last 7 days · ${o.zone}`)), `<div class="sd-activity" id="sdActivity"></div>`)}
      ${card("c12 sd-readings", say("各测点最新值", "Latest value of every tag"), e(say(`${o.tags.length} 个测点`, `${o.tags.length} tags`)),
        `<div class="sd-groups">${groups.map((g) => `<div class="sd-group"><h4>${e(group(g.name))}<small>${g.tags.length}</small></h4><div class="sd-tags">${g.tags.map(tile).join("")}</div></div>`).join("")}</div>`)}
    </div>`);
    activity();
    const counter=sheet().querySelector('[data-ds-number]');if(counter)window.DS?.countNumber(counter,counter.textContent);
    // A reading that changed since the last refresh lights its row once.
    const seen = s.seen || new Map(), now = new Map(o.tags.map((t) => [t.tag_id, JSON.stringify(t.last_value)]));
    if (!window.DS?.reduced() && !document.hidden) {
      for (const [id, v] of now) {
        if (!seen.has(id) || seen.get(id) === v) continue;
        const row = sheet().querySelector(`.sd-tag[data-open-tag="${id}"]`);
        window.DS?.flashRow(row);
      }
    }
    s.seen = now;
  }

  // Hours with notifications as thin bars on one baseline; an hour without a bar had none.
  function activity() {
    const host = $("sdActivity"), rows = s.overview?.activity || [];
    if (!host) return;
    if (!rows.length) { host.innerHTML = `<p class="sd-empty">${e(say("尚无记录", "Nothing indexed yet"))}</p>`; return; }
    const W = host.clientWidth, H = 132, left = 44, bottom = 22, top = 8;
    const t1 = rows[rows.length - 1].t + HOUR, t0 = Math.min(rows[0].t, t1 - 24 * HOUR), hours = (t1 - t0) / HOUR;
    const step = (W - left - 8) / hours, peak = Math.max(...rows.map((r) => r.events)), bar = Math.max(1, Math.min(24, step - 2));
    const y = (v) => top + (1 - v / peak) * (H - top - bottom);
    const days = [];
    for (let t = t0; t < t1; t += HOUR) if (local(t).slice(11, 13) === "00") days.push(t);
    const every = Math.max(1, Math.ceil(days.length / Math.max(1, Math.floor((W - left) / 70))));
    P2StableDOM(host, `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${e(say("每小时通知数", "Notifications per hour"))}">
      <defs><linearGradient id="sdActivityFade" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="${y(peak)}" y2="${y(0)}"><stop class="a" offset="0"/><stop class="b" offset="1"/></linearGradient></defs>
      ${[0, peak].map((v) => `<line class="grid" x1="${left}" x2="${W - 8}" y1="${y(v)}" y2="${y(v)}"/><text class="tick" x="${left - 6}" y="${y(v) + 4}" text-anchor="end">${int(v)}</text>`).join("")}
      ${days.filter((_, i) => i % every === 0).map((t) => `<text class="tick" x="${left + ((t - t0) / HOUR) * step}" y="${H - 5}">${local(t).slice(5, 10)}</text>`).join("")}
      ${rows.map((r) => { const x = left + ((r.t - t0) / HOUR) * step + (step - bar) / 2, h = Math.max(2, y(0) - y(r.events)), c = Math.min(4, h / 2, bar / 2);
        // rounded at the data end, square on the baseline
        return `<path class="bar${r.not_good ? " flag" : ""}" d="M ${x} ${y(0)} v ${c - h} q 0 ${-c} ${c} ${-c} h ${bar - 2 * c} q ${c} 0 ${c} ${c} v ${h - c} z"
          data-tip="${e(`${local(r.t).slice(5, 16)}
${int(r.events)} ${say("条通知", "notifications")}${r.not_good ? `
${int(r.not_good)} ${say("条非 good", "not good")}` : ""}`)}"/>`; }).join("")}
    </svg>`);
  }

  // ---- trends ---------------------------------------------------------------------------------
  const span = () => (s.custom ? s.custom[1] - s.custom[0] : PRESETS.find((p) => p[0] === s.preset)[1]);
  function range() {
    if (s.custom) return s.custom;
    const end = s.end ?? (s.status?.index.last_ms ?? Date.now()) + 1;
    return [end - span(), end];
  }
  const query = () => { const [a, b] = range(); return `tags=${s.picked.join(",")}&start=${encodeURIComponent(new Date(a).toISOString())}&end=${encodeURIComponent(new Date(b).toISOString())}`; };

  function trends() {
    const [a, b] = range();
    const names = s.picked.map((id) => tag(id)).filter(Boolean);
    paint(`<div class="wb-page">
      <div class="sd-filters">
        <div class="ds-segmented" id="sdPresets" role="group" data-ds-slide aria-label="${e(say("时间范围", "Time range"))}">${PRESETS.map(([id, , zh, en]) =>
          `<button aria-pressed="${!s.custom && s.preset === id}" data-preset="${id}" type="button">${e(say(zh, en))}</button>`).join("")}
          <button aria-pressed="${!!s.custom}" data-range type="button">${e(say("自定义", "Custom"))}</button></div>
        <div class="sd-steps"><button aria-label="${e(say("更早", "Earlier"))}" class="ds-btn ds-btn--icon ds-btn--sm" data-step="-1" type="button">${DS.icon("back")}</button>
          <span class="sd-window">${e(`${stamp(a)} — ${stamp(b).slice(b - a > DAY ? 0 : 11)}`)}</span>
          <button aria-label="${e(say("更晚", "Later"))}" class="ds-btn ds-btn--icon ds-btn--sm" data-step="1" type="button"${!s.custom && s.end == null ? " disabled" : ""}>${DS.icon("forward")}</button></div>
        <button class="ds-btn ds-btn--tonal ds-btn--sm" data-pick type="button">${DS.icon("tune")}<span>${e(say(`${names.length} 个测点`, `${names.length} tags`))}</span></button>
      </div>
      ${card("c12 sd-chart-card", say("趋势", "Trend"), `<span id="sdChartNote"></span>`, `<div class="sd-chart" id="sdChart" aria-busy="true"></div><div class="wb-legend" id="sdChartKey"></div>`)}
      ${card("c12", say("通知明细", "Notifications"), `<span id="sdRowsNote"></span>`,
        `<div class="sd-table-tools"><button aria-pressed="${s.notGood}" class="ds-chip" data-not-good type="button">${e(say("仅非 good", "Not good only"))}</button>
          <button class="ds-btn ds-btn--outlined ds-btn--sm" data-export type="button">${e(say("导出 CSV", "Export CSV"))}</button></div><div id="sdRows"></div>`)}
    </div>`);
    chart();
    rows();
  }

  function chart() {
    const host = $("sdChart"), data = s.series;
    if (!host) return;
    host.setAttribute("aria-busy", String(!data));
    if (!data) return;
    if(!window.Plotly){P2.plotly().then(chart,P2.fail);return;}
    const numeric = data.series.filter((x) => x.points.some((p) => (x.mode === "raw" ? p.v : p.last) != null) || x.before?.v != null);
    const texty = data.series.filter((x) => !numeric.includes(x));
    $("sdChartNote").textContent = say(`${s.zone} · 值保持到下一次通知 · 采集静默处断开`, `${s.zone} · a value holds until the next notification · broken where the collector was silent`);
    $("sdChartKey").innerHTML = (data.series.some((x) => x.mode === "bucket") ? `<span><i class="sd-key-band"></i>${e(say("时间桶内最小–最大", "min–max inside a time bucket"))}</span><span><i class="sd-key-line"></i>${e(say("桶内末值", "last value in the bucket"))}</span>` : `<span><i class="sd-key-line"></i>${e(say("每次通知", "every notification"))}</span>`) +
      (data.silent.length ? `<span><i class="sd-key-gap"></i>${e(say(`采集静默 ${data.silent.length} 段`, `${data.silent.length} collector silences`))}</span>` : "") +
      texty.map((x) => `<span>${e(tagName(tag(x.tag_id)))}：${e(say("文本或无数值，见明细", "text or no numbers, see the table"))}</span>`).join("");
    if (!numeric.length) { Plotly.purge(host); host.innerHTML = `<p class="sd-empty">${e(say("所选范围没有数值通知", "No numeric notifications in this range"))}</p>`; return; }
    if (host.querySelector(".sd-empty")) host.innerHTML = "";
    const x = (ms) => stamp(ms, true), line = P2.color("--ds-series-1"), ink = P2.color("--ds-on-surface-variant"), grid = P2.color("--ds-outline-variant");
    const edge = Math.min(data.end_ms, (data.last_ms ?? data.end_ms) + 1);  // nothing is known after the newest indexed reading
    const silentAt = (from, to) => data.silent.find((g) => g.start_ms < to && g.end_ms > from);
    const traces = [], annotations = [], shapes = [], layout = {};
    const height = Math.max(240, 50 + numeric.length * 156), label = 26 / (height - 42);  // room above each panel for its name
    numeric.forEach((series, k) => {
      const axis = k ? `y${k + 1}` : "y", t = tag(series.tag_id), xs = [], ys = [], lo = [], hi = [];
      if (series.mode === "raw") {
        // steps: the value before the window is held from the left edge unless a silence or too long a time lies between
        const held = series.before;
        if (held?.v != null && data.start_ms - held.t <= data.carry_ms && !silentAt(held.t, data.start_ms + 1)) { xs.push(x(data.start_ms)); ys.push(held.v); }
        let previous = held?.t ?? null;
        for (const p of series.points) {
          const gap = previous == null ? null : silentAt(previous, p.t);
          if (gap && xs.length) { xs.push(x(Math.max(gap.start_ms, data.start_ms)), x(Math.max(gap.start_ms, data.start_ms))); ys.push(ys[ys.length - 1], null); }
          if (p.q === "good" && p.v != null) { xs.push(x(p.t)); ys.push(p.v); } else if (xs.length) { xs.push(x(p.t)); ys.push(null); }
          previous = p.t;
        }
        const tail = previous == null ? null : silentAt(previous, edge);
        if (ys.length && ys[ys.length - 1] != null) { xs.push(x(tail ? tail.start_ms : edge)); ys.push(ys[ys.length - 1]); }
        traces.push({ x: xs, y: ys, yaxis: axis, type: "scatter", mode: "lines", line: { shape: "hv", width: 2, color: line }, connectgaps: false,
          name: tagName(t), hovertemplate: `%{y:,.2f} ${t.unit || ""}<extra>${tagName(t)}</extra>` });
      } else {
        // The line is the last value of each bucket and holds until the next bucket that has notifications
        // (no notification = no change); the band is the bucket's min-max and collapses onto the held value.
        const put = (ms, v, low, high) => { xs.push(x(ms)); ys.push(v); lo.push(low); hi.push(high); };
        const hold = (from, to) => {  // carry the current value from `from` up to `to`, or up to the silence that begins first
          const v = ys[ys.length - 1], gap = silentAt(from, to);
          if (v == null) return false;
          if (from < to) put(from, v, v, v);
          if (gap) { put(Math.max(gap.start_ms, from), v, v, v); put(Math.max(gap.start_ms, from), null, null, null); return false; }
          return true;
        };
        const held = series.before;
        if (held?.v != null && series.points.length && series.points[0].t > data.start_ms && data.start_ms - held.t <= data.carry_ms && !silentAt(held.t, data.start_ms + 1)) {
          put(data.start_ms, held.v, held.v, held.v);
          hold(data.start_ms, series.points[0].t);
        }
        let last = null;
        for (const p of series.points) {
          if (last != null && p.t > last + series.window_ms) hold(last + series.window_ms, p.t);
          put(Math.max(p.t, data.start_ms), p.last, p.low, p.high);
          last = p.t;
        }
        if (last != null && last + series.window_ms < edge && hold(last + series.window_ms, edge)) put(edge, ys[ys.length - 1], ys[ys.length - 1], ys[ys.length - 1]);
        else if (last != null && ys[ys.length - 1] != null) put(Math.min(last + series.window_ms, edge), ys[ys.length - 1], lo[lo.length - 1], hi[hi.length - 1]);
        const step = { shape: "hv" };
        traces.push({ x: xs, y: lo, yaxis: axis, type: "scatter", mode: "lines", line: { ...step, width: 0 }, connectgaps: false, hoverinfo: "skip", showlegend: false });
        traces.push({ x: xs, y: hi, yaxis: axis, type: "scatter", mode: "lines", line: { ...step, width: 0 }, fill: "tonexty", fillcolor: P2.color("--ds-series-1") + "26",
          connectgaps: false, customdata: lo, hovertemplate: `%{customdata:,.2f} – %{y:,.2f} ${t.unit || ""}<extra>${say("最小–最大", "min–max")}</extra>`, showlegend: false });
        traces.push({ x: xs, y: ys, yaxis: axis, type: "scatter", mode: "lines", line: { ...step, width: 2, color: line }, connectgaps: false, name: tagName(t),
          hovertemplate: `%{y:,.2f} ${t.unit || ""}<extra>${tagName(t)}</extra>` });
      }
      const share = 1 / numeric.length, top = 1 - k * share;
      layout[k ? `yaxis${k + 1}` : "yaxis"] = { domain: [top - share + (k < numeric.length - 1 ? 0.02 : 0), top - label], gridcolor: grid, zeroline: false, tickfont: { size: 12, color: ink }, automargin: true, nticks: 4, fixedrange: true };
      annotations.push({ xref: "paper", yref: "paper", x: 0, y: top, xanchor: "left", yanchor: "top", showarrow: false, bgcolor: P2.color("--ds-card"),
        text: `<b>${tagName(t)}</b>${t.unit ? ` · ${t.unit}` : ""} · ${series.mode === "raw" ? say(`${int(series.events)} 条通知`, `${int(series.events)} notifications`) : say(`每 ${length(series.window_ms)}`, `per ${length(series.window_ms)}`)}`,
        font: { size: 12, color: P2.color("--ds-on-surface") } });
    });
    for (const g of data.silent) {
      shapes.push({ type: "rect", xref: "x", yref: "paper", x0: x(Math.max(g.start_ms, data.start_ms)), x1: x(Math.min(g.end_ms, data.end_ms)), y0: 0, y1: 1, line: { width: 0 }, fillcolor: P2.color("--ds-on-surface") + "0f", layer: "below" });
    }
    host.style.height = `${height}px`;
    Promise.resolve(Plotly.react(host, traces, {
      ...layout, annotations, shapes, autosize: true, showlegend: false, hovermode: "x unified", hoversubplots: "axis",
      paper_bgcolor: "transparent", plot_bgcolor: "transparent", margin: { l: 56, r: 16, t: 8, b: 34 },
      font: { family: getComputedStyle(document.body).fontFamily, color: ink, size: 12 },
      hoverlabel: { bgcolor: P2.color("--ds-inverse-surface"), bordercolor: "transparent", font: { color: P2.color("--ds-inverse-on-surface"), size: 12 } },
      xaxis: { type: "date", hoverformat: "%Y-%m-%d %H:%M:%S", tickformatstops: [{ dtickrange: [null, 59999], value: "%H:%M:%S" },
        { dtickrange: [60000, 86399999], value: "%H:%M" }, { dtickrange: [86400000, null], value: "%m-%d" }], anchor: numeric.length > 1 ? `y${numeric.length}` : "y", range: [x(data.start_ms), x(data.end_ms)], gridcolor: grid, tickfont: { size: 12, color: ink }, showspikes: true, spikemode: "across", spikethickness: 1, spikecolor: ink, spikedash: "solid" },
    }, { responsive: true, displayModeBar: false })).then(()=>P2Charts.probe(host));
  }

  function rows() {
    const host = $("sdRows");
    if (!host) return;
    $("sdRowsNote").textContent = s.total == null ? "" : say(`窗口内 ${int(s.total)} 条 · 已载入 ${int(s.rows.length)} 条`, `${int(s.total)} in the window · ${int(s.rows.length)} loaded`);
    const body = s.rows.map((r) => { const t = tag(r.tag_id);
      return `<tr>${td(e(stamp(r.received_ms, true)), "text")}${td(e(t ? tagName(t) : r.tag_id), "text")}${td(`<span title="${e(String(r.value ?? ""))}">${e(value(r.value,t))}</span> <small>${e(t?.unit || "")}</small>`)}${td(qualityChip(r.quality) || "good")}${td(e(lag(r.ingested_ms == null ? null : r.ingested_ms - r.received_ms)))}${td(int(r.history_id))}</tr>`; });
    host.innerHTML = table([[say("接收时间", "Received"), 1], [say("测点", "Tag"), 1], [say("值", "Value")], [say("质量", "Quality")], [say("入库延迟", "Stored after")], [say("历史编号", "History id")]],
      body, s.notGood ? say("窗口内没有非 good 通知", "No not-good notifications in this window") : say("窗口内没有通知", "No notifications in this window")) +
      (s.next ? `<button class="ds-btn ds-btn--text sd-more" data-more type="button">${e(say("载入更多", "Load more"))}</button>` : "");
  }

  // ---- quality --------------------------------------------------------------------------------
  function quality() {
    const q = s.quality;
    if (!q) return skeleton();
    const bad = q.tags.reduce((n, t) => n + t.not_good, 0), all = q.tags.reduce((n, t) => n + t.events, 0), d = q.delays;
    const open = q.issues.filter((i) => i.resolved_ms == null);
    const current = d.current, recent = current?.store_after_receive_ms;
    const available = s.status?.sync?.status === 'caught_up' && s.status?.collector?.connected !== false;
    const clockState = available ? current?.state || 'unknown' : 'unavailable';
    const clockText = ({consistent: say('近期无负入库时间差', 'No recent negative storage intervals'),
      offset: say('近期仍有负时间差，需检查校时', 'Recent negative intervals; check clock sync'),
      stale: say('暂无新通知，无法确认当前时钟', 'No fresh notifications; clock status unconfirmed'),
      unavailable: say('采集或同步未就绪，暂不判断', 'Collection or sync unavailable; not assessed'),
      unknown: say('近期有效样本不足，暂不判断', 'Too few recent valid samples; not assessed')})[clockState];
    const historyNote = say(
      `历史抽样 ${int(d.sample_count ?? d.store_after_receive_ms?.n)} 条（${stamp(d.start_ms)} — ${stamp(d.end_ms)}）：${int(d.store_after_receive_ms?.negative || 0)} 条入库早于接收，${int(d.receive_after_source_ms?.negative || 0)} 条接收早于源时间。原始时间保留，不代表当前仍有偏差。`,
      `Historical sample: ${int(d.sample_count ?? d.store_after_receive_ms?.n)} records (${stamp(d.start_ms)} — ${stamp(d.end_ms)}); ${int(d.store_after_receive_ms?.negative || 0)} stored before reception, ${int(d.receive_after_source_ms?.negative || 0)} received before source time. Original timestamps are retained; these do not establish a current clock offset.`);
    const kpis = [
      kpi(say("非 good 通知", "Not-good notifications"), int(bad), `${q.end_ms - q.start_ms === DAY ? say("最近 24 小时", "Last 24 hours") : say("所选时间范围", "Selected time range")} · ${say(`共 ${int(all)} 条`, `${int(all)} notifications`)}`),
      kpi(say("采集静默", "Collector silence"), int(q.gaps.total), say(`合计 ${int(q.gaps.silent_minutes)} 分钟`, `${int(q.gaps.silent_minutes)} min in total`)),
      kpi(say("近期入库延迟 P95", "Recent storage delay · P95"), clockState === 'consistent' ? e(lag(recent?.p95)) : clockState === 'offset' ? say('时钟偏差', 'Clock offset') : '—', clockText),
      kpi(say("未处理的入库问题", "Open ingest issues"), int(open.length), say('解析或记录冲突', 'Parsing or record conflicts')),
    ];
    const gaps = q.gaps.rows.map((g) => `<tr class="sd-link" data-jump="${g.start_ms - 5 * MINUTE},${g.end_ms + 5 * MINUTE}" tabindex="0">${td(e(stamp(g.start_ms)), "text")}${td(e(stamp(g.end_ms)), "text")}${td(e(length(g.minutes * MINUTE)))}</tr>`);
    const tags = q.tags.filter((t) => t.not_good || t.quiet).sort((a, b) => b.not_good - a.not_good || (b.quiet_ms || 0) - (a.quiet_ms || 0)).slice(0, 40)
      .map((t) => `<tr class="sd-link" data-open-tag="${t.tag_id}" tabindex="0">${td(e(tagName(t)), "text")}${td(int(t.events))}${td(t.not_good ? `<span class="ds-chip ds-chip--sm" data-tone="alarm">${int(t.not_good)}</span>` : "0")}${td(e(ago(t.quiet_ms)))}</tr>`);
    const issues = q.issues.map((i) => `<tr>${td(int(i.history_id), "text")}${td(e(({ unreadable: say("无法解析", "Unreadable"), history_id_reused: say("历史编号内容冲突", "History id reused"), source_sequence_reused: say("采集序号内容冲突", "Collector sequence reused") })[i.reason] || i.reason), "text")}${td(e(stamp(i.detected_ms)))}${td(e(i.resolved_ms == null ? say("未处理", "Open") : say("已处理", "Resolved")))}</tr>`);
    paint(`<div class="wb-page">
      <section class="wb-card wb-hero sd-kpis"><div class="wb-kpis">${kpis.join("")}</div></section>
      ${card("c5", say("采集静默段", "Collector silences"), e(say("全部测点无通知的整分钟", "whole minutes without any notification")), table([[say("开始", "From"), 1], [say("结束", "To"), 1], [say("时长", "Length")]], gaps, say("所选范围内没有静默段", "No silence in this range")))}
      ${card("c7", say("需要留意的测点", "Tags to look at"), e(say(`${length(q.stale_after_ms)}以上未变化只作提示，稳定值同样不产生通知`, `no change for over ${length(q.stale_after_ms)} is a hint only: a steady value sends nothing either`)),
        table([[say("测点", "Tag"), 1], [say("通知", "Notifications")], [say("非 good", "Not good")], [say("最后变化", "Last change")]], tags, say("没有需要留意的测点", "Nothing to look at")))}
      ${card("c12", say("入库问题", "Ingest issues"), e(say("同步停在冲突记录之前", "the sync stops before a conflicting record")), table([[say("历史编号", "History id"), 1], [say("原因", "Reason"), 1], [say("发现时间", "Detected")], [say("状态", "State")]], issues, say("没有入库问题", "No ingest issues")) + `<details class="sd-clock-check"${sheet().querySelector(".sd-clock-check")?.open ? " open" : ""}><summary>${e(say("时间核对", "Timestamp checks"))}</summary><p>${e(say(`当前统计：最近 5 分钟内至多 100 条，至少 20 条有效入库时间，最新通知须在 1 分钟内。当前 ${int(recent?.n || 0)} 条；最新接收 ${stamp(current?.latest_received_ms)}。`, `Current sample: up to 100 records within 5 minutes, at least 20 valid storage timestamps, and a notification within the last minute. ${int(recent?.n || 0)} valid records; latest reception ${stamp(current?.latest_received_ms)}.`))}</p><p>${e(historyNote)}</p></details>`)}
    </div>`);
  }

  // ---- sources and export ---------------------------------------------------------------------
  function sources() {
    const x = s.sources;
    if (!x) return skeleton();
    const [a, b] = range();
    const src = x.sources.map((r) => `<tr>${td(e(r.source_id), "text")}${td(e(`${int(r.first_seq)} – ${int(r.last_seq)}`))}${td(int(r.events))}${td(e(stamp(r.first_ms)))}${td(e(stamp(r.last_ms)))}</tr>`);
    const OUTCOME = { caught_up: say("已同步", "In sync"), behind: say("同步中", "Syncing"), conflict: say("冲突", "Conflict"), regressed: say("编号回退", "Ids restarted"), unauthorized: say("被拒", "Refused"), unreachable: say("不可达", "Unreachable"), error: say("出错", "Error"), failed: say("失败", "Failed") };
    const rounds = x.rounds.map((r) => `<tr>${td(e(stamp(r.finished_ms)), "text")}${td(e(OUTCOME[r.outcome] || r.outcome), "text")}${td(int(r.inserted))}${td(int(r.aliased))}${td(int(r.quarantined))}${td(e(lag(r.request_ms)))}${td(int(r.committed_history_id))}</tr>`);
    const tags = x.tags.map((t) => `<tr>${td(e(tagName(t)), "text")}${td(e(t.name), "text")}${td(e(t.key || say("辅助读数", "auxiliary")), "text")}${td(t.unit ? `${e(t.unit)}${t.unit_confirmed ? " ✓" : ""}` : "—")}${td(e(t.last_kind || "—"))}${td(int(t.events))}${td(e(brief(t.first_ms)))}</tr>`);
    const withUnit = x.tags.filter((t) => t.unit), confirmed = withUnit.filter((t) => t.unit_confirmed).length;
    paint(`<div class="wb-page">
      ${card("c7", say("采集来源", "Collector sources"), `<div class="wb-chips"><span>${e(say("历史库世代", "archive"))} <b>${e(x.archive_key)}</b></span><span>${e(say("采集序号世代", "sequence epoch"))} <b>${e(x.source_epoch)}</b></span><span>${e(say("重复入库", "re-imports"))} <b>${int(x.aliases)}</b></span></div>`,
        table([[say("来源", "Source"), 1], [say("采集序号", "Sequence")], [say("通知", "Notifications")], [say("最早", "First")], [say("最新", "Latest")]], src, say("尚无记录", "Nothing indexed yet")))}
      ${card("c5", say("导出", "Export"), e(say(`单次上限 ${int(x.export_rows)} 条`, `up to ${int(x.export_rows)} rows at a time`)),
        `<dl class="sd-facts"><div><dt>${e(say("时间", "Window"))}</dt><dd>${e(`${stamp(a)} — ${stamp(b)}`)}</dd></div><div><dt>${e(say("测点", "Tags"))}</dt><dd>${e(s.picked.map((id) => tagName(tag(id))).join("、") || "—")}</dd></div>
          <div><dt>${e(say("内容", "Content"))}</dt><dd>${e(say("逐条通知 · 含质量、来源序号与查询条件", "every notification · with quality, source sequence and the query"))}</dd></div></dl>
        <div class="sd-export"><button class="ds-btn ds-btn--filled" data-export type="button">${e(say("导出 CSV", "Export CSV"))}</button><button class="ds-btn ds-btn--text" data-go="trends" type="button">${e(say("调整范围与测点", "Change window and tags"))}</button></div>`)}
      ${card("c12", say("最近的同步", "Recent sync rounds"), e(say("有入库或状态变化时记一条", "one line when records were stored or the state changed")), table([[say("完成时间", "Finished"), 1], [say("结果", "Outcome"), 1], [say("新增", "Stored")], [say("重复入库", "Re-imports")], [say("搁置", "Set aside")], [say("请求耗时", "Request time")], [say("水位", "Watermark")]], rounds, say("尚无同步记录", "No sync rounds yet")))}
      ${card("c12", say("测点字典", "Tag dictionary"), `<div class="wb-chips"><span>${e(say("映射版本", "mapping"))} <b>${e(x.map_version)}</b></span><span>${e(say("聚合口径", "aggregation rules"))} <b>${e(x.rules_version)}</b></span><span>${e(say("单位已在现场确认", "units confirmed on site"))} <b>${confirmed} / ${withUnit.length}</b></span></div>`,
        table([[say("名称", "Name"), 1], [say("现场短名", "Site name"), 1], [say("看板字段", "Dashboard field"), 1], [say("单位", "Unit")], [say("类型", "Kind")], [say("通知", "Notifications")], [say("最早", "First seen")]], tags, say("尚无测点", "No tags yet")))}
    </div>`);
  }

  const skeleton = () => { paint(`<div class="wb-page"><div class="wb-card c12 ds-skeleton sd-skeleton"></div><div class="wb-card c12 ds-skeleton sd-skeleton tall"></div></div>`); };
  function blank() {
    const st = s.status, [word] = st ? syncWord(st) : [say("正在连接", "Connecting")];
    paint(`<div class="wb-empty"><h2>${e(say("历史索引还没有记录", "The history index is still empty"))}</h2><p>${e(word)}${st?.sync.detail ? ` · ${e(st.sync.detail)}` : ""}</p></div>`);
  }

  // ---- loading --------------------------------------------------------------------------------
  const VIEW = { overview, trends, quality, sources };
  function render() {
    document.title = say("数据中心 · HA", "Data center · HA");
    $("sdTitle").textContent = say("数据中心", "Data center");
    $("sdMenuOffline").textContent = say("采集时间轴", "Recording timeline");
    $("sdNav").innerHTML = `<a class="studio-tab" id="sdBack" href="/data/">${e(say('← 参数对照','← Signals'))}</a>` + TABS.map(([id, zh, en]) => `<button aria-current="${id === s.tab ? "page" : "false"}" class="studio-tab${id === s.tab ? " is-active" : ""}" data-tab="${id}" type="button">${e(say(zh, en))}</button>`).join("");
    window.DS?.scan?.($("sdNav").parentElement);
    chip();
    if (s.status && s.status.index.last_ms == null) return blank();
    VIEW[s.tab]();
  }
  async function refresh(force, switching=false) {
    if (!force && (!P2.active() || (document.documentElement.dataset.siteEmbedded && !parent.P2?.active()))) return;
    if(switching&&s.tab!=='trends'&&Date.now()-(loadedAt.get(s.tab)||0)<10000)return;
    if(s.refreshing){s.refreshAgain ||= force;return;}
    const requested=s.tab;
    s.refreshing = true;
    try {
    const overviewRequest=(!s.tags.length||requested==='overview')?fetchOverview():null;
    const detailRequest=requested==='quality'?P2.api('/api/site/quality'):requested==='sources'?P2.api('/api/site/sources'):null;
    const [next,detail]=await Promise.all([overviewRequest,detailRequest]);
    if(next){
      s.overview=next;
      if(!s.status||next.now_ms>=s.status.now_ms)s.status=next;
      s.zone=next.zone;
      s.tags = s.overview.tags;
      if(pendingContext)setContext(pendingContext);
      if (!s.picked.length) s.picked = DEFAULT_KEYS.map((k) => s.tags.find((t) => t.key === k)?.tag_id).filter(Boolean);
      if (!s.picked.length) s.picked = s.tags.slice(0, 2).map((t) => t.tag_id);
    }
    if(detail)s[requested]=detail;
    loadedAt.set(requested,Date.now());s.error='';chip();
    if(requested!==s.tab)return;
    if (!s.status || s.status.index.last_ms == null) return render();
    if (s.tab === "overview") return overview();
    if (s.tab === "trends" && (force || (!s.custom && s.end == null && !s.zoomed))) return await loadTrends(force);
    if (s.tab === "quality") return quality();
    if (s.tab === "sources") return sources();
    } catch(cause){s.error=cause.message;chip();throw cause;
    } finally { s.refreshing = false;if(s.refreshAgain){s.refreshAgain=false;queueMicrotask(P2.guard(()=>refresh(true,true)));} }
  }
  async function loadTrends(redraw) {
    if (redraw) s.zoomed = false;
    const mine = ++s.loading;
    if (redraw) { s.rows = []; s.next = null; s.total = null; trends(); }
    const [series, page] = await Promise.all([P2.api(`/api/site/series?${query()}`), redraw || !s.rows.length ? P2.api(`/api/site/events?${query()}&limit=100${s.notGood ? "&quality=bad" : ""}`) : null]);
    if (mine !== s.loading || s.tab !== "trends") return;
    s.series = series;
    if (page) { s.rows = page.rows; s.next = page.next; s.total = page.total; }
    if (!$("sdChart")) trends(); else { chart(); if (page) rows(); }
    const plot = $("sdChart");
    if (plot?.on && !plot._siteZoomBound) { plot._siteZoomBound=true; plot.on("plotly_relayout", (event) => { if (Object.keys(event).some(k => k.startsWith("xaxis.range"))) s.zoomed=true; if(event["xaxis.autorange"]) s.zoomed=false; }); }
    const [a, b] = [series.start_ms, series.end_ms];
    const window_ = document.querySelector(".sd-window");
    if (window_) window_.textContent = `${stamp(a)} — ${stamp(b).slice(b - a > DAY ? 0 : 11)}`;
  }
  async function more() {
    const page = await P2.api(`/api/site/events?${query()}&limit=200&after=${s.next}${s.notGood ? "&quality=bad" : ""}`);
    s.rows.push(...page.rows); s.next = page.next;
    rows();
  }
  async function exportCsv() {
    const response = await fetch(`/api/site/export?${query()}`);
    if (!response.ok) { const body = await response.json().catch(() => ({})); DS.snackbar(body.detail || `HTTP ${response.status}`); return; }
    const url = URL.createObjectURL(await response.blob()), link = document.createElement("a");
    link.href = url; link.download = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") || "")?.[1] || "plasma2-history.csv";
    link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function go(tab, then) {
    if(tab==='trends'&&document.documentElement.dataset.siteEmbedded){
      const [a,b]=range();window.dispatchEvent(new CustomEvent('phase2:site-explore',{detail:{start:pad(a),end:pad(b-1),keys:s.picked.map(id=>tag(id)?.key).filter(Boolean),records:false}}));return;
    }
    s.tab = tab; if(tab==='trends')s.series=null;window.dispatchEvent(new CustomEvent('phase2:site-view',{detail:{tab}})); render(); P2.guard(async () => { await refresh(true,true); then?.(); })(); }

  // ---- pickers --------------------------------------------------------------------------------
  function openTags() {
    const chosen = new Set(s.picked), groups = [];
    for (const t of s.tags) { let g = groups.find((x) => x.name === t.group); if (!g) groups.push(g = { name: t.group, tags: [] }); g.tags.push(t); }
    $("sdTagsTitle").textContent = say("选择测点", "Choose tags");
    $("sdTagList").innerHTML = groups.map((g) => `<fieldset><legend>${e(group(g.name))}</legend>${g.tags.map((t) =>
      `<label class="sd-check"><input type="checkbox" value="${t.tag_id}"${chosen.has(t.tag_id) ? " checked" : ""}/><span>${e(tagName(t))}</span><small>${e(t.unit || (t.last_kind === "str" ? say("文本", "text") : ""))}</small></label>`).join("")}</fieldset>`).join("");
    const count = () => { const n = $("sdTagList").querySelectorAll("input:checked").length; $("sdTagsCount").textContent = say(`已选 ${n} / 8`, `${n} of 8`);
      $("sdTagsApply").disabled = n < 1 || n > 8; };
    $("sdTagList").onchange = count; count();
    $("sdTags").querySelector("[data-close]").textContent = say("取消", "Cancel");
    $("sdTagsApply").textContent = say("应用", "Apply");
    $("sdTags").showModal();
  }
  const pad = (ms) => stamp(ms).replace(" ", "T");
  function openRange() {
    const [a, b] = range();
    $("sdRangeTitle").textContent = say("选择时间范围", "Choose a time range");
    $("sdRangeZone").textContent = s.zone;
    $("sdRangeStartLabel").textContent = say("开始", "From"); $("sdRangeEndLabel").textContent = say("结束", "To");
    $("sdRangeStart").value = pad(a); $("sdRangeEnd").value = pad(b);
    $("sdRangeError").hidden = true;
    $("sdRange").querySelector("[data-close]").textContent = say("取消", "Cancel");
    $("sdRangeApply").textContent = say("应用", "Apply");
    $("sdRange").showModal();
  }
  // A time typed here is a wall-clock time in the display zone; the server reads it the same way.
  async function applyRange() {
    const start = $("sdRangeStart").value, end = $("sdRangeEnd").value;
    try {
      const probe = await P2.api(`/api/site/series?tags=${s.picked[0]}&start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}&points=200`);
      s.custom = [probe.start_ms, probe.end_ms]; s.end = null;
      $("sdRange").close();
      go("trends");
    } catch (cause) { $("sdRangeError").textContent = cause.message; $("sdRangeError").hidden = false; }
  }

  function bindTip() {
    const box = $("sdTip");
    const show = (target, x, y) => { box.textContent = target.dataset.tip; box.hidden = false;
      const w = box.offsetWidth, h = box.offsetHeight;
      box.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, x - w / 2))}px`; box.style.top = `${y - h - 14 < 8 ? y + 18 : y - h - 14}px`; };
    sheet().addEventListener("pointermove", (ev) => { const t = ev.target.closest?.("[data-tip]"); if (t) show(t, ev.clientX, ev.clientY); else box.hidden = true; });
    sheet().addEventListener("pointerleave", () => { box.hidden = true; });
  }

  P2.guard(async () => {
    P2.bindPrefs(() => render());
    new MutationObserver(() => render()).observe(document.documentElement, { attributes: true, attributeFilter: ["lang", "data-theme"] });
    $("sdNav").addEventListener("click", (ev) => { const b = ev.target.closest("[data-tab]"); if (b && b.dataset.tab !== s.tab) { sheet().scrollTop = 0; go(b.dataset.tab); } });
    const act = P2.guard(async (ev) => {
      const t = ev.target.closest("[data-preset],[data-range],[data-step],[data-pick],[data-not-good],[data-export],[data-more],[data-open-tag],[data-jump],[data-go]");
      if (!t || (ev.type === "keydown" && !(ev.key === "Enter" && t.matches("tr")))) return;
      if (t.dataset.preset) { s.preset = t.dataset.preset; s.custom = null; s.end = null; return go("trends"); }
      if ("range" in t.dataset) return openRange();
      if (t.dataset.step) { const [a, b] = range(), w = b - a, newest = (s.status?.index.last_ms ?? Date.now()) + 1;
        const end = Math.min(newest, b + Number(t.dataset.step) * w);
        if (s.custom) s.custom = [end - w, end]; else s.end = end >= newest ? null : end;
        return go("trends"); }
      if ("pick" in t.dataset) return openTags();
      if ("notGood" in t.dataset) { s.notGood = !s.notGood; return loadTrends(true); }
      if ("export" in t.dataset) return exportCsv();
      if ("more" in t.dataset) return more();
      if (t.dataset.openTag) {
        const selected = tag(Number(t.dataset.openTag));
        if (!selected) return;
        s.picked = [selected.tag_id];
        if (!selected.key && document.documentElement.dataset.siteEmbedded && parent.P2SiteRecords) {
          const end = selected.last_ms ?? s.status.index.last_ms;
          return parent.P2SiteRecords.openTag(selected.tag_id, pad(end - span()), pad(end));
        }
        return go("trends");
      }
      if (t.dataset.jump) { s.custom = t.dataset.jump.split(",").map(Number); return go("trends"); }
      if (t.dataset.go) return go(t.dataset.go);
    });
    sheet().addEventListener("click", act);
    sheet().addEventListener("keydown", act);
    document.querySelectorAll(".sd-dialog [data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
    $("sdTagsApply").addEventListener("click", () => { s.picked = [...$("sdTagList").querySelectorAll("input:checked")].map((i) => Number(i.value)); $("sdTags").close(); go(s.tab === "sources" ? "sources" : "trends"); });
    $("sdRangeForm").addEventListener("submit", (ev) => { ev.preventDefault(); P2.guard(applyRange)(ev); });  // prevented here: the guard runs later
    let width = 0;
    new ResizeObserver(() => { const w = sheet().clientWidth; if (w !== width) { width = w; if (s.tab === "overview") activity(); } }).observe(sheet());
    bindTip();
    const wanted = new URLSearchParams(location.search).get("view");
    if (TABS.some(([id]) => id === wanted)) s.tab = wanted;
    window.P2SiteData={setContext,show(tab){if(!TABS.some(([id])=>id===tab))return;if(tab!==s.tab){sheet().scrollTop=0;go(tab);}else window.dispatchEvent(new Event('resize'));},getState:()=>({tab:s.tab,refreshing:!!s.refreshing})};
    render();
    try{await refresh(true);}catch(cause){P2.fail(cause);}
    detailTimer=setInterval(P2.guard(() => refresh(false)), 10_000);
    summaryTimer=setTimeout(refreshSummary,1000);
    document.addEventListener('visibilitychange',()=>{if(!document.hidden&&!summaryBusy){clearTimeout(summaryTimer);refreshSummary();}});
    window.addEventListener('pagehide',()=>{closed=true;clearTimeout(summaryTimer);clearInterval(detailTimer);});
    window.addEventListener('pageshow',event=>{if(event.persisted){closed=false;detailTimer=setInterval(P2.guard(()=>refresh(false)),10_000);refreshSummary();}});
  })();
})();
