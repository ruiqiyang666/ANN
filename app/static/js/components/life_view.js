/* Electrode life models: the v3 hazard layer and the v4 trees / GRU network / fusion.

   Every model here answers the same question per processing origin - how likely is the end of life
   within h processing hours - and is read the same way: the dial shows the median remaining hours
   with the model's 10-90 % range, the warning is its own score against its threshold. A model that
   is a neural network shows its neurons; the others show the probability curve itself, since there
   are no neurons to draw. The range is wide by nature (ten observed ends of life), so it is always
   printed beside the median; the warning score is uncalibrated and is printed as a score. */
(() => {
  "use strict";
  const { $, fmt, escape: e, kv } = P2;
  const say = (zh, en) => P2.say(zh, en);
  const set = (id, value) => { const node = $(id); if (id === "rulValue") P2Display.readout(node,value); else if (node && node.textContent !== value) node.textContent = value; };
  const models = new Map();
  let config = null, entered = null, last = null, hover = null, drawn = "";
  const DIAL_HOURS = 30;
  const FEATURE = {
    vsd_mean_5m: ["电压波动 · 5 分钟", "Voltage ripple · 5 min", "V"],
    vsd_mean_30m: ["电压波动 · 30 分钟", "Voltage ripple · 30 min", "V"],
    vsd_mean_3h: ["电压波动 · 3 小时", "Voltage ripple · 3 h", "V"],
    vsd60: ["电压波动 · 60 秒", "Voltage ripple · 60 s", "V"],
    vsd_ratio: ["电压波动 / 本周期基线", "Voltage ripple / cycle baseline", "×"],
    v_std_5m: ["电压起伏 · 5 分钟", "Voltage spread · 5 min", "V"],
    v_std_30m: ["电压起伏 · 30 分钟", "Voltage spread · 30 min", "V"],
    d_peak_30m: ["较周期峰值下降 · 30 分钟", "Drop from cycle peak · 30 min", "V"],
    d_peak_3h: ["较周期峰值下降 · 3 小时", "Drop from cycle peak · 3 h", "V"],
    d_5m_3h: ["近 5 分钟较 3 小时下降", "Last 5 min below last 3 h", "V"],
    d_30m_base: ["较周期基线下降 · 30 分钟", "Drop from cycle baseline · 30 min", "V"],
    v_slope_30m: ["电压斜率 · 30 分钟", "Voltage slope · 30 min", "V/h"],
    v_slope_3h: ["电压斜率 · 3 小时", "Voltage slope · 3 h", "V/h"],
    v_low53_30m: ["低于 53 V 占比 · 30 分钟", "Share below 53 V · 30 min", ""],
    margin51_30m: ["距 51 V 余量 · 中位", "Margin to 51 V · median", "V"],
    margin51_q10: ["距 51 V 余量 · 低分位", "Margin to 51 V · low decile", "V"],
    v_min_30m: ["最低电压 · 30 分钟", "Lowest voltage · 30 min", "V"],
    cool_loss_kw_d_base: ["冷却水带走热量 − 基线", "Cooling heat loss − baseline", "kW"],
    cool_dT_d_base: ["冷却水温升 − 基线", "Cooling water rise − baseline", "°C"],
    therm_eff_d_base: ["热效率 − 基线", "Thermal efficiency − baseline", ""],
    power_d_base: ["功率 − 基线", "Power − baseline", "kW"],
    power_std_30m: ["功率起伏 · 30 分钟", "Power spread · 30 min", "kW"],
    therm_eff_slope_3h: ["热效率斜率 · 3 小时", "Thermal efficiency slope · 3 h", "/h"],
    // further inputs of the v5 / v6 research candidates
    log_vsd_30m: ["电压波动对数 · 30 分钟", "Log voltage ripple · 30 min", ""],
    age_h: ["本电极已加工", "Processed on this electrode", "h"],
    since_restart_h: ["距上次重启", "Since last restart", "h"],
    cum_low53_h: ["累计低于 53 V", "Total time below 53 V", "h"],
    cum_vsd_hi_h: ["累计高波动", "Total time with high ripple", "h"],
    tte51_h: ["外推至 51 V", "Extrapolated time to 51 V", "h"],
    v_first1h: ["首小时电压", "Voltage in the first hour", "V"],
    vsd_slope_3h: ["波动斜率 · 3 小时", "Ripple slope · 3 h", "V/h"],
    v_slope_10h: ["电压斜率 · 10 小时", "Voltage slope · 10 h", "V/h"],
    v60: ["电压 · 60 秒", "Voltage · 60 s", "V"],
  };
  // The learners of the fusion model, grouped so that a chart never needs more than four hues.
  const MEMBER = {
    logit3: ["逻辑层", "Logistic layers", 2], logit5: ["逻辑层", "Logistic layers", 2], logit23: ["逻辑层", "Logistic layers", 2],
    hgb: ["提升树", "Boosted trees", 3], net: ["GRU 网络", "GRU network", 4],
  };
  const featureName = (key) => { const f = FEATURE[key]; return f ? say(f[0], f[1]) : key; };
  const featureUnit = (key) => FEATURE[key]?.[2] || "";
  const clock = (iso) => (iso ? iso.slice(11, 19) : "—");
  const score = (v) => (Number.isFinite(v) ? fmt(v, 3) : "—");
  const hours = (v) => (Number.isFinite(v) ? `${fmt(v, 1)} h` : "—");
  const range = (pair) => (Array.isArray(pair) ? `${fmt(pair[0], 1)}–${fmt(pair[1], 1)} h` : "—");
  const percent = (v) => P2Display.percent(v);
  const minutes = (seconds) => say(`${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒`, `${Math.floor(seconds / 60)} min ${seconds % 60} s`);
  const modelName = (m = config) => say(m.name, m.name_en);
  const neural = (m = config) => m.family === "neural";

  const shows = (s) => !!s?.life && models.has(s.model_id) && s.life.model_id === s.model_id;
  const state = (x) => !x || x.status !== "ok" ? say("非加工时段", "Not processing")
    : x.alarm_active ? say("已预警", "Alert") : x.above ? say("待确认", "Confirming") : say("未预警", "No alert");
  const idle = () => say("当前不在加工原点", "Not at a processing origin");

  function captions() {
    const caption = (index, zh, en) => document.querySelectorAll(`[data-real28-caption='${index}']`).forEach((node) => {
      const value = say(zh, en);
      if (node.textContent !== value) node.textContent = value;
    });
    caption(1, "剩余件数", "Products left");
    caption(2, "预警评分", "Warning score");
    caption(3, "模型输入", "Model inputs");
    if (neural()) caption(4, "寿命网络", "Life network"); else caption(4, "到寿概率", "End-of-life probability");
    caption(5, "预警判断", "Alert decision");
    caption(6, "剩余寿命", "Remaining life");
    caption(7, "预警状态", "Alert state");
    caption(9, "寿命范围", "Life range (P10–90)");
    const tile = $("gunHealthOutput")?.closest(".metric-tile")?.querySelector("span");
    if (tile) tile.textContent = say("模型", "Model");
    const extra = $("additionalOutputsLabel");
    if (extra) { extra.removeAttribute("data-i18n"); extra.textContent = say("末期时间分布", "End-of-life timing"); }
  }

  // Half dial of the remaining processing hours: pointer = median, band = the 10–90 % range.
  function gauge(x) {
    const svg = $("gaugeCanvas"), cx = 160, cy = 119, r = 91;
    const point = (h, radius) => { const a = Math.PI + (Math.min(DIAL_HOURS, Math.max(0, h)) / DIAL_HOURS) * Math.PI; return [cx + Math.cos(a) * radius, cy + Math.sin(a) * radius]; };
    const arc = (from, to, color, width) => {
      const a = point(from, r), b = point(to, r);
      return `<path d="M ${a.join(" ")} A ${r} ${r} 0 0 1 ${b.join(" ")}" fill="none" stroke="${P2.color(color)}" stroke-width="${width}"/>`;
    };
    const ok = x?.status === "ok", value = ok ? x.rul_hours : null;
    const ticks = [0, 10, 20, 30].map((v) => {
      const a = point(v, r + 10), b = point(v, r + 15), label = point(v, r + 27);
      return `<path d="M ${a.join(" ")} L ${b.join(" ")}" stroke="${P2.color("--line-strong")}" stroke-width="1"/>` +
        `<text x="${label[0]}" y="${label[1] + 3}" fill="${P2.color("--muted")}" font-size="18" text-anchor="middle">${v}</text>`;
    }).join("");
    const span = ok ? arc(x.rul_interval_hours[0], Math.max(x.rul_interval_hours[0] + 0.15, x.rul_interval_hours[1]), x.alarm_active ? "--red" : "--line-strong", 7) : "";
    const tip = point(value ?? 0, r - 12), angle = Math.PI + (Math.min(DIAL_HOURS, Math.max(0, value ?? 0)) / DIAL_HOURS) * Math.PI;
    const dx = -Math.sin(angle) * 3, dy = Math.cos(angle) * 3;
    const pointer = value == null ? "" :
      `<g id="gaugePointer"><path d="M ${cx + dx} ${cy + dy} L ${tip.join(" ")} L ${cx - dx} ${cy - dy} Z" fill="${P2.color("--text")}"/><circle cx="${cx}" cy="${cy}" r="5" fill="${P2.color("--panel")}" stroke="${P2.color("--text")}" stroke-width="2"/></g>`;
    svg.innerHTML = arc(0, DIAL_HOURS, "--line", 7) + span + ticks + pointer;
    svg.setAttribute("aria-label", value == null ? say("当前无剩余寿命估计", "No remaining-life estimate at this moment")
      : say(`剩余加工寿命中位估计 ${fmt(value, 1)} 小时，范围 ${range(x.rul_interval_hours)}；实验估计，不是倒计时`,
            `Median remaining processing life ${fmt(value, 1)} h, range ${range(x.rul_interval_hours)}; experimental, not a countdown`));
  }

  const horizonName = (h) => say(`${fmt(h.hours, 0)} 小时内到寿`, `End of life within ${fmt(h.hours, 0)} h`);
  // The horizon figures come from a curve fitted on ten observed ends: shown as model estimates.
  const horizonValue = (h) => percent(h.probability);
  const horizonLabel = (h) => (h < 1 ? say(`${Math.round(h * 60)} 分`, `${Math.round(h * 60)} min`) : `${fmt(h, h % 1 ? 1 : 0)} h`);

  // ---- the probability curve of a model that is not a neural network ---------------------------
  // One line: P(end of life within h) at the model's twelve horizons, equally spaced, against the
  // historical base rate; in the large view the learners of the fusion are drawn as well.
  function curveSeries(x, detailed) {
    const list = [{ key: "model", name: detailed ? modelName() : say(config.short, config.short_en), slot: 1, values: x.curve, main: true }];
    if (detailed && x.members?.length > 1) {
      for (const m of x.members) list.push({ key: m.name, name: say(MEMBER[m.name][0], MEMBER[m.name][1]), slot: MEMBER[m.name][2], values: m.curve });
    }
    if (x.base) list.push({ key: "base", name: say("历史基准", "Historical base rate"), slot: 0, values: x.base });
    return list;
  }

  function curve(host, x, detailed) {
    let box = host.querySelector(":scope > .life-curve");
    if (!box) {
      box = document.createElement("div");
      box.className = "life-curve";
      box.innerHTML = '<div class="life-members"></div><div class="life-plot" tabindex="0"><svg></svg><div class="life-tip" hidden></div></div><div class="life-data"><table class="life-table"></table></div>';
      host.append(box);
      const plot = box.querySelector(".life-plot");
      const at = (ev) => { const g = plot._geometry; if (!g) return null; const p = Math.round((ev.clientX - plot.getBoundingClientRect().left - g.left) / g.step); return Math.min(g.count, Math.max(1, p)); };
      plot.addEventListener("pointermove", (ev) => { hover = at(ev); paintHover(plot); });
      plot.addEventListener("pointerleave", () => { hover = null; paintHover(plot); });
      plot.addEventListener("focus", () => { if (hover == null) { hover = 3; paintHover(plot); } });
      plot.addEventListener("blur", () => { hover = null; paintHover(plot); });
      plot.addEventListener("keydown", (ev) => {
        if (!["ArrowLeft", "ArrowRight"].includes(ev.key) || !plot._geometry) return;
        hover = Math.min(plot._geometry.count, Math.max(1, (hover ?? 3) + (ev.key === "ArrowRight" ? 1 : -1)));
        paintHover(plot); ev.preventDefault();
      });
    }
    box.hidden = false;
    const plot = box.querySelector(".life-plot"), svg = plot.querySelector("svg");
    const ok = x.status === "ok" && Array.isArray(x.curve);
    const series = ok ? curveSeries(x, detailed) : [];
    // Legend: one entry per hue, in a fixed order; identity never rests on colour alone.
    const legend = [];
    for (const s of series) if (!legend.some((l) => l.name === s.name)) legend.push(s);
    box.querySelector(".life-members").innerHTML = legend.map((s) =>
      `<span class="life-key" data-slot="${s.slot}"><i></i>${e(s.name)}</span>`).join("");
    const W = plot.clientWidth, H = plot.clientHeight;
    if (!ok || W < 80 || H < 60) {
      svg.innerHTML = ""; plot._geometry = null;
      svg.setAttribute("aria-label", ok ? "" : idle());
      box.querySelector(".life-table").innerHTML = "";
      if (!ok) box.querySelector(".life-members").innerHTML = `<span class="life-idle">${e(idle())}</span>`;
      return;
    }
    const hs = config.curve_hours, count = hs.length;
    const left = 38, right = 12, top = 8, bottom = 22, step = (W - left - right) / count, height = H - top - bottom;
    const px = (p) => left + p * step, py = (v) => top + (1 - Math.min(1, Math.max(0, v))) * height;
    // Where a given number of hours sits between the equally spaced horizons (linear inside a step).
    const place = (h) => { const knots = [0, ...hs]; let k = knots.findIndex((v) => v >= h); if (k < 0) return count; if (k === 0) return 0;
      return k - 1 + (h - knots[k - 1]) / (knots[k] - knots[k - 1]); };
    const path = (values) => "M " + [0, ...values].map((v, p) => `${px(p).toFixed(1)} ${py(v).toFixed(1)}`).join(" L ");
    const grid = [0, 0.5, 1].map((v) => `<line class="grid" x1="${left}" x2="${W - right}" y1="${py(v)}" y2="${py(v)}"/>` +
      `<text class="tick" x="${left - 6}" y="${py(v) + 4}" text-anchor="end">${v * 100}%</text>`).join("");
    const wanted = W > 520 ? [0.333, 1, 2, 4, 8, 12, 16, 24] : W > 300 ? [1, 4, 8, 24] : [1, 8, 24];
    const ticks = hs.map((h, i) => (wanted.some((w) => Math.abs(w - h) < 0.01) ? `<text class="tick" x="${px(i + 1)}" y="${H - 6}" text-anchor="middle">${e(horizonLabel(h))}</text>` : "")).join("");
    const main = series.find((s) => s.main);
    const area = `${path(main.values)} L ${px(count).toFixed(1)} ${py(0).toFixed(1)} L ${px(0).toFixed(1)} ${py(0).toFixed(1)} Z`;
    const lines = series.filter((s) => !s.main).map((s) => `<path class="line slot-${s.slot}${s.slot ? " member" : ""}" d="${path(s.values)}"/>`).join("");
    // The reported remaining life on the same axis: the 10–90 % range as a bar, the median as a ringed dot on the curve.
    const [lo, hi] = x.rul_interval_hours, mid = x.rul_hours, cap = hs[count - 1];
    const band = `<rect class="band" x="${px(place(lo)).toFixed(1)}" y="${(py(0) - 5).toFixed(1)}" width="${Math.max(3, px(place(Math.min(hi, cap))) - px(place(lo))).toFixed(1)}" height="4" rx="2"/>`;
    const mx = px(place(Math.min(mid, cap))), my = py(mid >= cap ? main.values[count - 1] : 0.5);
    const label = say(`中位 ${hours(mid)}`, `Median ${hours(mid)}`), flip = mx > W - right - 96;
    const median = `<circle class="dot" cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="4.5"/>` +
      `<text class="value" x="${(mx + (flip ? -9 : 9)).toFixed(1)}" y="${Math.max(top + 12, my - 8).toFixed(1)}" text-anchor="${flip ? "end" : "start"}">${e(label)}</text>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", say(
      `${modelName()}：1 小时内到寿 ${percent(x.horizons[0].probability)}，4 小时内 ${percent(x.horizons[1].probability)}，8 小时内 ${percent(x.horizons[2].probability)}；剩余寿命中位 ${hours(mid)}，范围 ${range(x.rul_interval_hours)}`,
      `${modelName()}: end of life within 1 h ${percent(x.horizons[0].probability)}, 4 h ${percent(x.horizons[1].probability)}, 8 h ${percent(x.horizons[2].probability)}; median remaining life ${hours(mid)}, range ${range(x.rul_interval_hours)}`));
    svg.innerHTML = `${grid}${ticks}<path class="wash" d="${area}"/>${lines}<path class="line slot-1" d="${path(main.values)}"/>${band}${median}` +
      `<g class="cross" hidden><line class="cross-line" y1="${top}" y2="${py(0)}"/>${series.map((s) => `<circle class="cross-dot slot-${s.slot}" r="4"/>`).join("")}</g>`;
    plot._geometry = { left, step, count, px, py, series, hs };
    // The same numbers as a table, for readers who do not use the chart.
    box.querySelector(".life-table").innerHTML = `<caption>${e(say("各时间点的到寿概率", "End-of-life probability by horizon"))}</caption><thead><tr><th>${e(say("时间", "Horizon"))}</th>` +
      series.map((s) => `<th>${e(s.name)}</th>`).join("") + "</tr></thead><tbody>" +
      hs.map((h, i) => `<tr><th>${e(horizonLabel(h))}</th>${series.map((s) => `<td>${percent(s.values[i])}</td>`).join("")}</tr>`).join("") + "</tbody>";
    paintHover(plot);
  }

  function paintHover(plot) {
    const g = plot._geometry, cross = plot.querySelector(".cross"), tip = plot.querySelector(".life-tip");
    if (!g || !cross || hover == null) { if (cross) cross.setAttribute("hidden", ""); tip.hidden = true; return; }
    const p = Math.min(g.count, hover), x = g.px(p);
    cross.removeAttribute("hidden");
    const line = cross.querySelector(".cross-line");
    line.setAttribute("x1", x); line.setAttribute("x2", x);
    cross.querySelectorAll(".cross-dot").forEach((dot, k) => { dot.setAttribute("cx", x); dot.setAttribute("cy", g.py(g.series[k].values[p - 1])); });
    // Values lead, names follow; built with textContent because names come from the model bundle.
    tip.replaceChildren();
    const head = document.createElement("b");
    head.textContent = say(`${horizonLabel(g.hs[p - 1])} 内到寿`, `End of life within ${horizonLabel(g.hs[p - 1])}`);
    tip.append(head);
    for (const s of g.series) {
      const row = document.createElement("span"), key = document.createElement("i"), value = document.createElement("strong"), name = document.createElement("em");
      row.className = "life-tip-row"; key.dataset.slot = s.slot;
      value.textContent = percent(s.values[p - 1]); name.textContent = s.key === "model" || s.key === "base" ? s.name : `${s.name} · ${s.key}`;
      row.append(key, value, name); tip.append(row);
    }
    tip.hidden = false;
    const w = tip.offsetWidth, room = plot.clientWidth;
    tip.style.left = `${Math.max(4, Math.min(room - w - 4, x + (x > room / 2 ? -w - 10 : 10)))}px`;
  }

  // The stage that shows neurons for a network shows the curve for the other models.
  function stage(s, force) {
    const x = s.life, surfaces = [[document.querySelector(".neural-surface"), false], [document.querySelector(".neural-detail-surface"), true]];
    const key = [s.model_id, x.origin, x.status, P2.lang(), document.documentElement.dataset.theme, ...surfaces.map(([h]) => `${h?.clientWidth}x${h?.clientHeight}`)].join("|");
    const show = !neural();
    for (const [host, detailed] of surfaces) {
      if (!host) continue;
      host.querySelectorAll(":scope > canvas, :scope > .neural-overlay").forEach((node) => { node.hidden = show; });
      const box = host.querySelector(":scope > .life-curve");
      if (!show) { if (box) box.hidden = true; continue; }
      if (force || key !== drawn || !box) curve(host, x, detailed);
    }
    drawn = key;
    const title = $("networkModalTitle");
    if (title) title.textContent = show ? say("到寿概率曲线", "End-of-life probability") : say("神经元与连接", "Neurons & connections");
  }

  function draw(s, tab) {
    const x = s.life, ok = x.status === "ok";
    config = models.get(s.model_id);
    last = s;
    if (entered !== s.model_id) {
      entered = s.model_id;
      document.documentElement.dataset.realtimeModel = "life";
      document.documentElement.dataset.lifeFamily = config.family;
      document.querySelector(".output-tabs").hidden = true;
      drawn = "";
    }
    captions();
    set("riskBadge", config.research ? say("研究候选 · 留出回放", "Research · held-out") : say("寿命 · 实验", "Life · experimental"));
    $("riskBadge").title = config.research ? say(
      "研究候选，未发布：显示研究运行中由未见过该电极周期的模型给出的逐原点预测，页面不运行模型权重",
      "Research candidate, not released: shows the per-origin predictions made by the model that never saw this electrode cycle; no weights run on this page") : "";
    $("riskBadge").className = "status-pill pending";
    set("rulValue", ok ? hours(x.rul_hours) : "—");
    set("confidence", ok ? range(x.rul_interval_hours) : "—");
    set("nearFailure", ok ? fmt(x.rul_pieces, 0) : "—");
    set("anomalyScore", ok ? score(x.score) : "—");
    set("gunHealthOutput", say(config.short, config.short_en));
    gauge(x);
    $("alertSummary").className = `alert-summary ${ok && x.alarm_active ? "danger" : "pending"}`;
    $("alertSummary").innerHTML = `<strong>${e(state(x))}${ok && x.alarm_active ? ` · ${clock(x.alarm_at)}` : ""}</strong>`;
    $("alertSummary").title = ok && x.alarm_active ? say(`首次报警 ${clock(x.alarm_at)}，已持续 ${minutes(x.alarm_age_s)}`, `First alarm ${clock(x.alarm_at)}, ${minutes(x.alarm_age_s)} ago`) : "";
    $("warningBrief").hidden = true;
    set("inputHealth", s.instrument?.inputs ? `${Object.values(s.instrument.inputs).filter((v) => v != null).length} / 28` : "—");
    // The shared figure also keeps the 28 input curves of its large view current.
    P2NeuralView.update(neural() ? s.neural || null : null, s);
    stage(s);
    const head = document.querySelector("[data-stage-block='2'] .pipeline-head strong");
    if (head) head.textContent = neural() ? say("寿命网络", "Life network") : say("到寿概率", "End-of-life probability");
    if (!neural()) set("neuronStatus", ok ? say("12 个时间点", "12 horizons") : say("待加工", "Idle"));
    $("neuronStatus").title = config.family === "neural" && config.members?.[0] === "net"
      ? say("左：GRU 隐状态与 23 项特征（第一组权重）；右：12 个时间点的到寿概率", "Left: GRU state and the 23 features (first weight set); right: end-of-life probability at 12 horizons")
      : neural() ? say("一层逻辑风险单元：每个输出节点是一个时间段内到寿的风险", "One layer of logistic hazard units: each output node is the risk of the end falling in one time bin") : "";
    $("featureSummary").innerHTML = `<div class="trend-summary-note">${say("当前加工原点", "Current origin")} · ${ok ? clock(x.origin) : "—"}</div>` +
      [[say("本电极已加工", "Processed on this electrode"), ok ? hours(x.age_hours) : "—"]]
        .concat(ok ? x.inputs.slice(0, 2).map((i) => [featureName(i.key), i.value == null ? "—" : `${fmt(i.value, 2)} ${featureUnit(i.key)}`]) : [])
        .map(([k, v]) => `<div class="trend-summary-row"><span>${e(k)}</span><strong>${e(v)}</strong></div>`).join("");
    $("riskSummary").innerHTML = `<div class="summary-count"><b class="risk-word">${e(state(x))}</b></div>` +
      [[say("评分", "Score"), ok ? score(x.score) : "—"], [say("阈值", "Threshold"), ok ? fmt(x.threshold, 2) : "—"],
        [say("首次报警", "First alarm"), ok && x.alarm_active ? clock(x.alarm_at) : "—"]]
        .map(([k, v]) => `<div class="risk-score-row"><span>${e(k)}</span><strong>${e(v)}</strong></div>`).join("");
    $("predictionQuick").innerHTML = ok ? x.horizons.map((h) => kv(horizonName(h), horizonValue(h))).join("") +
      kv(say("本电极已加工", "Processed on this electrode"), hours(x.age_hours))
      : kv(say("预测状态", "Prediction status"), state(x));
    provenance(s);
    complete(s, tab);
  }

  function provenance(s) {
    const x = s.life, ok = x.status === "ok";
    const cards = [
      [say("剩余寿命", "Remaining life"), ok ? hours(x.rul_hours) : "—", ""],
      [say("预警状态", "Alert state"), state(x), ok && x.alarm_active ? "warning" : ok ? "normal" : ""],
      [say("首次报警", "First alarm"), ok && x.alarm_active ? clock(x.alarm_at) : "—", ""],
    ];
    $("outputWarningReasons").innerHTML = `<div class="status-explanations">${cards.map(([label, value, css]) =>
      `<article><span>${e(label)}</span><strong class="${css}">${e(value)}</strong></article>`).join("")}</div>`;
  }

  function complete(s) {
    if (!$("inspectionModal").open) return;
    const x = s.life;
    provenance(s);
    if (x.status !== "ok") { $("completeOutput").innerHTML = kv(say("预测状态", "Prediction status"), idle()); return; }
    $("completeOutput").innerHTML =
      kv(say("寿命范围（10–90%）", "Life range (10–90%)"), range(x.rul_interval_hours)) +
      kv(say("剩余可喷件数", "Remaining products"), `${fmt(x.rul_pieces, 0)}（${fmt(x.rul_interval_pieces[0], 0)}–${fmt(x.rul_interval_pieces[1], 0)}）`) +
      kv(say(`${x.horizons.map((h) => fmt(h.hours, 0)).join(" / ")} 小时内到寿`, `End of life within ${x.horizons.map((h) => fmt(h.hours, 0)).join(" / ")} h`),
        x.horizons.map(horizonValue).join(" / ")) +
      kv(say("预警评分 / 阈值", "Warning score / threshold"), `${score(x.score)} / ${fmt(x.threshold, 2)}`) +
      kv(say("连续越阈原点", "Consecutive origins above threshold"), `${x.confirmations} / ${x.confirm_needed}`) +
      kv(say("本电极已加工", "Processed on this electrode"), `${hours(x.age_hours)} · ${fmt(x.age_pieces, 0)} ${say("件", "products")}`) +
      kv(say("加工原点", "Processing origin"), `${clock(x.origin)} · ${say(`${x.origin_age_s} 秒前`, `${x.origin_age_s} s ago`)}`);
  }

  function summaries(s) {
    const x = s.life, ok = x.status === "ok";
    const features = document.querySelector('[data-detail="features"]');
    if (!features.hidden) set("inspectionTitle", say("模型输入", "Model inputs"));
    if (!document.querySelector('[data-detail="risk"]').hidden) set("inspectionTitle", say("预警判断", "Alert decision"));
    if (!$("lifeInputs")) {
      features.replaceChildren();
      const host = document.createElement("div");
      host.id = "lifeInputs";
      features.append(host);
    }
    $("lifeInputs").innerHTML = `<p class="risk-detail-note">${say(
      `${config.features} 项特征 · 来自 ${config.sensors} 路读数 · 偏离训练中位数最大的 6 项`,
      `${config.features} features from ${config.sensors} readings · the six furthest from the training median`)}</p>` +
      (ok ? `<div class="risk-decision-table electrode-inputs"><div class="risk-decision-head"><span>${say("特征", "Feature")}</span><span>${say("当前值", "Value")}</span><span>${say("标准化", "Scaled")}</span><span></span></div>` +
        x.inputs.map((i) => `<div class="risk-decision-row"><span>${e(featureName(i.key))}</span><strong>${i.value == null ? "—" : `${fmt(i.value, 2)} ${e(featureUnit(i.key))}`}</strong><span>${fmt(i.z, 2)}</span><span></span></div>`).join("") + "</div>"
        : `<p class="p2-note">${e(idle())}</p>`);
    const p = config.alarm_policy, ev = config.evaluation.events, life = config.evaluation.life;
    $("riskScale").innerHTML = `<p class="risk-detail-note">${say(
      `连续 ${p.confirm_origins} 个原点越阈报警 · ${p.release_seconds / 60} 分钟释放 · ${p.cooldown_seconds / 60} 分钟冷却`,
      `Alarm after ${p.confirm_origins} consecutive origins over the threshold · released after ${p.release_seconds / 60} min · ${p.cooldown_seconds / 60} min cooldown`)}</p>` +
      `<div class="risk-decision-table"><div class="risk-decision-head"><span>${say("输出", "Output")}</span><span>${say("当前值", "Value")}</span><span>${say("阈值", "Threshold")}</span><span>${say("判断", "Decision")}</span></div>` +
      (ok ? `<div class="risk-decision-row"><span>${say("末期预警评分", "End-of-life warning score")}</span><strong>${score(x.score)}</strong><span>${fmt(x.threshold, 2)}</span><span>${e(state(x))}</span></div>` +
        `<div class="risk-decision-row"><span>${say("剩余寿命（中位）", "Remaining life (median)")}</span><strong>${hours(x.rul_hours)}</strong><span>—</span><span>${range(x.rul_interval_hours)}</span></div>` +
        x.horizons.map((h) => `<div class="risk-decision-row"><span>${e(horizonName(h))}</span><strong>${horizonValue(h)}</strong><span>—</span><span>—</span></div>`).join("") : "") +
      "</div>" + (ok ? "" : `<p class="p2-note">${e(idle())}</p>`) +
      `<p class="risk-detail-note">${say(
        `${config.research ? (config.warning?.source === "v6_warning_head" ? "研究候选 · 预警取自 v6 独立预警头 · " : "研究候选 · 预警取自模型 1 小时到寿概率 · ") : ""}留一周期 · ${ev.total_events} 次末期：提前 ≥20 分钟 ${ev.hit20}，偏晚 ${ev.late}，漏报 ${ev.missed} · 误报 ${ev.false_alarms} 条 / ${fmt(ev.operating_hours, 0)} h · 寿命中位误差 ${fmt(life.mae, 1)} h（末 2 小时 ${fmt(life.mae_last2h, 1)} h）`,
        `${config.research ? (config.warning?.source === "v6_warning_head" ? "Research candidate · warning from the separate v6 head · " : "Research candidate · warning is the model's own 1 h probability · ") : ""}Leave-one-cycle-out · ${ev.total_events} ends of life: ${ev.hit20} alarmed ≥20 min ahead, ${ev.late} late, ${ev.missed} missed · ${ev.false_alarms} false alarms in ${fmt(ev.operating_hours, 0)} h · median-life error ${fmt(life.mae, 1)} h (${fmt(life.mae_last2h, 1)} h in the last 2 h)`)}</p>`;
    const reasons = !ok ? [idle()] : x.alarm_active
      ? [say(`末期预警评分连续越过阈值 ${fmt(x.threshold, 2)}，于 ${clock(x.alarm_at)} 报警`, `The warning score stayed at the ${fmt(x.threshold, 2)} threshold and alarmed at ${clock(x.alarm_at)}`)]
      : [say("当前未触发电极末期预警", "No electrode end-of-life alert is active")];
    $("alertFeed").innerHTML = reasons.map((r) => `<div class="p2-note">${e(r)}</div>`).join("");
  }

  function statusLine(s, fallback) {
    const x = s.life;
    return x.status === "ok" ? `${fallback} · ${say("原点", "origin")} ${clock(x.origin)}` : `${fallback} · ${state(x)}`;
  }

  // Back to another model: undo what that view does not rewrite on its own.
  function leave() {
    if (!entered) return;
    entered = null; last = null; hover = null; drawn = "";
    delete document.documentElement.dataset.realtimeModel;
    delete document.documentElement.dataset.lifeFamily;
    document.querySelector(".output-tabs").hidden = false;
    $("lifeInputs")?.remove();
    $("neuronStatus").removeAttribute("title");
    $("alertSummary").removeAttribute("title");
    $("riskBadge").removeAttribute("title");
    document.querySelectorAll(".neural-surface, .neural-detail-surface").forEach((host) => {
      host.querySelector(":scope > .life-curve")?.remove();
      host.querySelectorAll(":scope > canvas, :scope > .neural-overlay").forEach((node) => { node.hidden = false; });
    });
    const title = $("networkModalTitle");
    if (title) title.textContent = say("神经元与连接", "Neurons & connections");
    const extra = $("additionalOutputsLabel");
    if (extra) extra.textContent = say("更多预测指标", "More predictions");
  }

  // The curve is drawn to the size of its box: the large view has no size until it opens.
  const redraw = () => { if (entered && last) requestAnimationFrame(() => entered && last && stage(last, true)); };
  addEventListener("resize", redraw);
  document.addEventListener("click", (ev) => { if (ev.target.closest?.("#networkZoomBtn")) redraw(); });

  // Describe the lifetime method; research provenance stays in the group and details.
  function researchDescription(m) {
    const methods = {
      v5_aft_linear: ["线性关系估计寿命", "Linear life estimate"],
      v5_aft_xgb: ["树模型拟合非线性寿命", "Nonlinear life via trees"],
      v5_pch_linear: ["线性估计各时段风险", "Linear risk per time bin"],
      v5_pch_mlp: ["小型网络估计分段风险", "Network risk per time bin"],
      v6_ipcw_hgb: ["删失加权预测寿命分位", "Weighted life quantiles"],
      v6_cqrnn: ["直接回归 19 个寿命分位", "19 life quantiles via CQRNN"],
      v6_mix: ["双组分分布拟合寿命", "Two-component life mixture"],
      v6_rsf: ["生存树汇总寿命分布", "Pooled survival trees"],
    };
    const method = methods[m.id.replace(/\d+$/, "")] || ["估计寿命分布", "Life distribution estimate"];
    return `${say(...method)} · ${say(`${m.features} 特征`, `${m.features} features`)}`;
  }

  window.P2Life = {
    setup(d) {
      models.clear();
      for (const m of d.life_models || []) models.set(m.id, m);
    },
    options: () => [...models.values()].map((m) => ({ id: m.id, label: say(m.name, m.name_en),
      desc: m.research ? researchDescription(m) : say(m.describe, m.describe_en),
      group: m.research ? say(`研究候选 · ${m.generation}`, `Research candidates · ${m.generation}`) : say("电极寿命", "Electrode life") })),
    shows, draw, complete, summaries, statusLine, leave,
  };
})();
