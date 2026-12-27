/* Training workbench: how every trained model scored. Read-only.

   One surface, no tabs:
     the list     every model as a row beside the rest, with the figure of the task in view; filter by task, sort by that
                  figure. It scrolls on its own, so any model is a click away whatever the stage shows.
     the stage    with nothing open: the headline figures over the field, where every model is a point on one axis per
                  figure and pointing at a model (a row, a point, a headline) joins its points;
                  with a model open: its record - its figures with their place among all models, then the evidence
                  that exists for it (predictions through a held-out cycle, outcome at each end of life, risk by rule).
                  Closing the record brings the field back. Arrow keys walk through the models.
   The page carries no prose; a term explains itself on hover, focus or tap.
   Numbers come from /api/real/experiments (the bundles' own training contracts and frozen
   evaluations) and /static/research/life-research.json (scripts/export_life_research.py). */
(() => {
  "use strict";
  const { $, fmt, escape: e } = P2;
  const say = (zh, en) => P2.say(zh, en);
  const sheet = () => $("wbSheet");
  const icon = (name) => window.DS?.icon(name) || "";
  const draw = (...args) => P2.plotly().then(() => P2.plot(...args)).catch(P2.fail);
  let record = null, research = null, list = [], order = [], hot = null, spots = new Map();
  const axes = new Map();
  const ui = { filter: "all", dir: 0, model: null, cycle: null, event: null };

  // ---- vocabulary ------------------------------------------------------------------------------
  const TASK = { voltage: ["电压偏低", "Low voltage"], feedrate: ["送料超限", "Feed rate"], hopper_pressure: ["料斗压力", "Hopper pressure"] };
  const ALGO = { extra_trees: "ExtraTrees", histgb: "HistGB" };
  const NAME = {
    hazard: ["风险层", "Hazard layer"], life_tree: ["提升树", "Boosted trees"], life_gru: ["GRU 网络", "GRU network"], life_fusion: ["融合", "Fusion"],
    aft_linear6: ["AFT 线性 · 6", "AFT linear · 6"], aft_xgb6: ["AFT XGBoost · 6", "AFT XGBoost · 6"], aft_xgb23: ["AFT XGBoost · 23", "AFT XGBoost · 23"],
    pch_linear6: ["分段风险 线性 · 6", "Piecewise hazard linear · 6"], pch_mlp6: ["分段风险网络 · 6", "Piecewise hazard net · 6"], pch_mlp23: ["分段风险网络 · 23", "Piecewise hazard net · 23"],
    km_landmark: ["KM 基线 · 全体", "KM baseline · pooled"], km_age: ["KM 基线 · 按龄", "KM baseline · by age"],
    ipcw_hgb6: ["IPCW 分位树 · 6", "IPCW quantile trees · 6"], ipcw_hgb32: ["IPCW 分位树 · 32", "IPCW quantile trees · 32"],
    cqrnn6: ["分位数网络 · 6", "Quantile network · 6"], cqrnn32: ["分位数网络 · 32", "Quantile network · 32"], mix6: ["对数正态混合 · 6", "Lognormal mixture · 6"], mix32: ["对数正态混合 · 32", "Lognormal mixture · 32"],
    rsf32: ["随机生存森林 · 32", "Random survival forest · 32"], nested_selected: ["内层自动选型", "Nested selection"],
    warn_logit6: ["预警头 · 逻辑回归 6", "Warning head · logistic 6"], warn_hgb32: ["预警头 · 提升树 32", "Warning head · boosted trees 32"],
    weibull5_r025: ["Weibull · 5", "Weibull · 5"], weibull6_r025: ["Weibull · 6", "Weibull · 6"], weibull5_r250: ["Weibull · 5 · 强正则", "Weibull · 5 · strong ridge"],
    lognormal5_r025: ["对数正态 · 5", "Lognormal · 5"], lognormal6_r025: ["对数正态 · 6", "Lognormal · 6"], lognormal5_r250: ["对数正态 · 5 · 强正则", "Lognormal · 5 · strong ridge"],
    loglogistic5_r025: ["对数逻辑 · 5", "Log-logistic · 5"], loglogistic5_r250: ["对数逻辑 · 5 · 强正则", "Log-logistic · 5 · strong ridge"],
    nested_pool: ["内层自动选型", "Nested selection"], geo3: ["三族固定平均", "Fixed three-family average"],
  };
  // One line per term, shown on hover or focus.
  const GLOSS = {
    loco: ["留一周期：轮流拿出一个电极周期不参与训练，只用它打分；14 个周期各做一次", "Leave one cycle out: each electrode cycle in turn is kept out of training and used only for scoring; 14 runs"],
    forward: ["时间前向：只用较早的周期训练，在之后的周期上打分；共 3 个时间块", "Forward in time: train on earlier cycles only and score on later ones; 3 blocks"],
    frozen: ["冻结划分：按时间把 14 个周期固定分成训练 5、验证 3、测试 6，只有测试周期计分", "Frozen split: the 14 cycles are fixed in time order as 5 train, 3 validation, 6 test; only the test cycles count"],
    baseline: ["常数基线：不看任何读数，始终按历史寿命的中位数回答", "Constant baseline: ignores every reading and always answers with the historical median life"],
    mae: ["全程误差：预测的剩余寿命与实际相差多少加工小时，对整个周期取平均；留一周期评估", "Overall error: hours between the predicted and the actual remaining life, averaged over the whole cycle; leave one cycle out"],
    last2h: ["末 2 小时误差：只看到寿前最后 2 个加工小时", "Last-2 h error: only the final two processing hours before the end"],
    cover: ["区间覆盖：模型给出的 10%–90% 范围实际包住真实寿命的比例；目标 80%", "Interval coverage: how often the model's 10–90% range contains the true life; the target is 80%"],
    hit: ["提前命中：在第一件失败产品开始加工前至少 20 分钟报警", "On time: the alarm came at least 20 min before the first failed product started"],
    false: ["误报：报警之后没有到寿；按每 100 加工小时计", "False alarm: an alarm that no end of life followed; per 100 processing hours"],
    risk: ["越界：留出的一周里产品越过工艺限值；这里是提前报出的次数", "Rule break: a product crossing a process limit in the hold-out week; counted when alarmed ahead"],
    ap: ["平均精度 AP：把高分排在真实事件之前的能力，1 为最好", "Average precision: how well high scores rank ahead of real events; 1 is best"],
    intrain: ["这个周期参与过该模型的训练，不计入成绩", "This cycle was used to train the model; it does not count"],
    inval: ["这个周期用来选型和定阈值，不计入成绩", "This cycle was used to choose the model and its threshold; it does not count"],
    refmark: ["参照：不看读数的 KM 基线，或由内层交叉验证自动挑出的候选；不参与“最低”的比较", "Reference: a KM baseline that reads nothing, or the candidate an inner cross-validation picked; left out of the headline figures"],
  };
  const pair = (map, key) => (map[key] ? say(map[key][0], map[key][1]) : key);
  const tip = (key) => say(GLOSS[key][0], GLOSS[key][1]);
  const term = (label, key) => `<span class="wb-term" tabindex="0" data-ds-tip="${e(tip(key))}">${e(label)}</span>`;
  const modelName = (key) => pair(NAME, key);
  const h = (v, d = 2) => (v == null ? "—" : fmt(v, d));
  const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
  const date = (t) => (t ? t.slice(5, 10).replace("-", "/") : "—");
  const sum = (items) => items.reduce((a, b) => a + (b || 0), 0);

  // ---- building blocks -------------------------------------------------------------------------
  const td = (v, cls = "") => `<td${cls ? ` class="${cls}"` : ""}>${v}</td>`;
  const hits = (n, total) => `<span class="wb-hits" role="img" aria-label="${n} / ${total}">${Array.from({ length: total }, (_, i) => `<i${i < n ? ' class="on"' : ""}></i>`).join("")}</span>`;
  const seg = (id, items, current, attr, cls = "") => {
    const filter = id === 'wbFilter';
    return `<div class="wb-seg${filter ? ' studio-nav' : ''}${cls}" id="${id}" role="group" ${filter ? 'data-studio-nav data-studio-defer data-studio-stage="#wbMain"' : 'data-ds-slide data-ds-accent data-ds-stage="#wbMain"'}>${items.map(([k, label, small]) =>
      `<button class="${filter ? 'studio-tab ' : ''}${k === current ? "is-active" : ""}" aria-pressed="${k === current}" data-${attr}="${e(k)}" type="button">${e(label)}${small ? `<small>${e(small)}</small>` : ""}</button>`).join("")}</div>`;
  };
  const count = (v, d) => `<span data-count="${v}" data-d="${d}">${h(v, d)}</span>`;
  const outcomeKey = (ev) => (ev.hit20 ? "met" : ev.late ? "late" : "missed");
  const outcome = (ev) => ({ met: say("提前命中", "On time"), late: say("迟报", "Late"), missed: say("漏报", "Missed") })[outcomeKey(ev)];
  const falseBudget = () => { const b = research?.protocol?.false_budget_per_hour ?? record?.electrode?.protocol?.false_budget_per_hour; return b == null ? null : b * 100; };

  // ---- the models ------------------------------------------------------------------------------
  const isBase = (m) => m.key.startsWith("km_");
  const isNested = (m) => m.key === "nested_selected" || m.key === "nested_pool";
  // Every model as one record: { id, gen (the short tag), label, name (tag + label), kind, ref (a reference or an
  // automatic pick, never "the best"), life, warn, warnFwd, risk }.
  function build() {
    const out = [], r = record?.real28, el = record?.electrode, v3 = record?.life, v4 = record?.survival;
    const held = (ev) => (ev?.events ? { protocol: "loco", hit: ev.events.hit20, late: ev.events.late, missed: ev.events.missed, total: ev.events.total_events, false: ev.events.false_alarms,
      hours: ev.events.operating_hours, per100: ev.events.false_alarms_per_hour * 100,
      cell: (id) => { const c = ev.cycles.find((x) => x.event?.id === id); return c ? { ...c.event, counted: true } : null; } } : null);
    const counted = (a) => (a ? { protocol: "loco", hit: a.hit, late: a.late, missed: a.missed, total: a.events, false: a.false, hours: a.hours, per100: a.false_per_100h } : null);
    if (r) {
      const rows = Object.keys(r.tasks).map((k) => { const t = r.tasks[k], b = t.blind_week, n = r.neural?.[k]?.historical_comparison;
        return { k, algo: ALGO[t.algorithm] || t.algorithm, events: b.events, tree: b.events_alarmed_in_advance, treeFalse: b.false_alarms_per_100_hours, treeAp: b.average_precision,
          net: n ? n.alarms.detected_events : null, netFalse: n ? n.alarms.false_alerts_per_100_hours : null, netAp: n ? n.ranking.average_precision : null }; });
      const net = rows.some((x) => x.net != null), total = sum(rows.map((x) => x.events)), tree = sum(rows.map((x) => x.tree)), label = say("28 参数风险网络", "28-input risk networks");
      out.push({ id: "real28", gen: "ANN", label, name: label, kind: `3 × MLP ${(r.architecture || []).join("→")}`,
        risk: { hit: net ? sum(rows.map((x) => x.net)) : tree, total, tree: net ? tree : null, rows } });
    }
    if (el) {
      const t = el.summary.evaluation.splits.test, label = say("电极末期预警 GRU-16", "Electrode warning GRU-16");
      out.push({ id: "electrode", gen: "GRU", label, name: label, kind: `GRU ${el.summary.architecture.join("→")}`,
        warn: { protocol: "frozen", hit: t.hit20, late: t.late, missed: t.missed, total: t.total_events, false: t.false_alarms, hours: t.operating_hours, per100: t.false_alarms_per_hour * 100,
          cell: (id) => { const v = el.data.events.find((x) => x.id === id); return v ? { ...v, counted: v.split === "test" } : null; } },
        cases: true });
    }
    for (const m of research?.models || []) {
      const label = modelName(m.key);
      out.push({ id: m.id, gen: m.gen, label, name: `${m.gen} ${label}`, ref: isBase(m) || isNested(m),
        life: { ...m.loco, fwd: m.forward }, warn: held(m.gen === "v3" ? v3?.evaluation : m.gen === "v4" ? v4?.evaluation?.[m.key] : null) || counted(m.alarms?.loco),
        warnFwd: counted(m.alarms?.forward), cycles: m.cycles });
    }
    for (const w of research?.warning || []) {
      const label = w.id === "nested_selected" ? say("预警头 · 内层选型", "Warning head · nested") : modelName(w.id);
      out.push({ id: `v6w:${w.id}`, gen: "v6", label, name: `v6 ${label}`, warn: counted(w.loco), warnFwd: counted(w.forward) });
    }
    return out;
  }
  // The observed ends of life the warnings are scored on.
  const ends = () => (record?.life ? record.life.evaluation.cycles.filter((c) => c.event).map((c) => ({ id: c.event.id, time: c.event.time, cycle: c.cycle }))
    : (record?.electrode?.data.events || []).filter((v) => v.is_eol && v.scored).map((v) => ({ id: v.id, time: v.time, cycle: v.cycle })));

  // ---- the figures -----------------------------------------------------------------------------
  // One entry per figure, read by the field, the board and the record alike.
  //   better: "low" | "high" | "target" (nearest to ref)   share: a 0..1 ratio   lane: drawn in the field
  //   cap: the axis stops at ref × cap, a model beyond it sits on the edge       zero: the axis starts at 0
  const METRICS = [
    { key: "mae", task: "life", zh: "全程误差", en: "Overall error", unit: "h", gloss: "mae", better: "low", d: 2, lane: true, cap: 1.5,
      get: (m) => m.life?.mae, text: (m) => h(m.life.mae), ref: () => research?.baseline?.mae ?? null },
    { key: "last2h", task: "life", zh: "末 2 小时误差", en: "Last-2 h error", unit: "h", gloss: "last2h", better: "low", d: 2, lane: true, cap: 1.5,
      get: (m) => m.life?.last2h, text: (m) => h(m.life.last2h), ref: () => research?.baseline?.last2h ?? null },
    { key: "coverage", task: "life", zh: "区间覆盖", en: "Interval coverage", unit: "", gloss: "cover", better: "target", share: true, lane: true,
      get: (m) => m.life?.coverage, text: (m) => pct(m.life.coverage), ref: () => research?.protocol?.nominal_interval ?? 0.8 },
    { key: "hit", task: "warn", zh: "预警命中", en: "Warned ahead", unit: "", gloss: "hit", better: "high", share: true, lane: true,
      get: (m) => (m.warn ? m.warn.hit / m.warn.total : null), text: (m) => `${m.warn.hit} / ${m.warn.total}`, ref: () => null },
    { key: "per100", task: "warn", zh: "误报 / 100 h", en: "False / 100 h", unit: "", gloss: "false", better: "low", d: 1, lane: true, zero: true,
      get: (m) => m.warn?.per100, text: (m) => h(m.warn.per100, 1), ref: falseBudget },
    { key: "risk", task: "risk", zh: "越界报出", en: "Rule breaks caught", unit: "", gloss: "risk", better: "high", share: true,
      get: (m) => (m.risk ? m.risk.hit / m.risk.total : null), text: (m) => `${m.risk.hit} / ${m.risk.total}`, ref: () => null },
  ];
  // Lower is better after this: the figure, its negative, or its distance from the target.
  const merit = (mt, v) => (mt.better === "low" ? v : mt.better === "high" ? -v : Math.abs(v - mt.ref()));
  // The axis a figure sits on, the same in the field and in every strip of a record.
  function axisOf(mt) {
    if (axes.has(mt.key)) return axes.get(mt.key);
    const vs = list.map(mt.get).filter((v) => v != null), ref = mt.ref();
    let lo = 0, hi = 1;
    if (!mt.share) {
      const max = Math.max(...vs, ref ?? -Infinity), min = Math.min(...vs, ref ?? Infinity);
      lo = mt.zero ? 0 : Math.floor((min - 0.2) * 2) / 2;
      hi = Math.ceil((mt.cap && ref ? Math.min(max, ref * mt.cap) : max * 1.04) * 2) / 2;
    }
    const ax = { lo, hi, ref, at: (v) => Math.max(0, Math.min(1, (v - lo) / (hi - lo))), off: (v) => v > hi + 1e-9 };
    axes.set(mt.key, ax);
    return ax;
  }
  const FILTERS = [["all", "全部", "All"], ["life", "剩余寿命", "Life"], ["warn", "末期预警", "Warning"], ["risk", "越界风险", "Rule risk"]];
  const shown = (mt) => (ui.filter === "all" || ui.filter === mt.task) && list.some((m) => mt.get(m) != null);

  // ---- the list: every model, always beside the rest -----------------------------------------------
  // One row a model with the figure of the task in view. Its order is the order the arrow keys walk.
  const listed = () => METRICS.find((mt) => mt.key === (ui.filter === "warn" ? "hit" : ui.filter === "risk" ? "risk" : "mae"));
  function rail() {
    const f = ui.filter, mt = listed(), base = research?.baseline;
    let rows = list.filter((m) => f === "all" || m[f]);
    if (base && mt.key === "mae") rows.push({ base: true, gen: "REF", label: say("常数基线", "Constant baseline"), life: base });
    if (ui.dir) rows = rows.map((m, i) => [mt.get(m), i, m]).sort((a, b) => (a[0] == null) - (b[0] == null) || (a[0] == null ? 0 : (merit(mt, a[0]) - merit(mt, b[0])) * ui.dir) || a[1] - b[1]).map((x) => x[2]);
    order = rows.filter((m) => !m.base).map((m) => m.id);
    const inner = (m) => `<span class="wb-gen">${e(m.gen)}</span><b>${e(m.label)}</b><i>${mt.get(m) == null ? "" : e(mt.text(m))}</i>`;
    return `<header class="wb-rail-head">${seg("wbFilter", FILTERS.filter(([k]) => k === "all" || list.some((m) => m[k])).map(([k, zh, en]) => [k, say(zh, en)]), f, "filter")}
        <div class="wb-rail-cols"><span>${e(say("模型", "Model"))}<small>${order.length}</small></span>
          <button class="wb-sort" data-sort data-dir="${ui.dir}" data-ds-tip="${e(tip(mt.gloss))}" type="button">${e(say(mt.zh, mt.en))}${mt.unit ? ` ${mt.unit}` : ""}<i></i></button></div></header>
      <div class="wb-list" id="wbList">${rows.map((m) => (m.base ? `<div class="wb-row is-base">${inner(m)}</div>`
        : `<button class="wb-row" data-model="${e(m.id)}" aria-pressed="${m.id === ui.model}" type="button">${inner(m)}</button>`)).join("")}</div>`;
  }

  // ---- the stage with nothing open: the headline figures over the field ------------------------------
  function main() {
    const lanes = METRICS.filter((mt) => mt.lane && shown(mt));
    const key = (mark, text, gloss) => `<span${gloss ? ` class="wb-term" tabindex="0" data-ds-tip="${e(tip(gloss))}"` : ""}>${mark}${e(text)}</span>`;
    if (!lanes.length) return `<p class="wb-none">${e(say("选择一个模型查看", "Choose a model to open its record"))}</p>`;
    const heads = records();
    return `<section class="wb-card wb-field"><header><h3>${e(say("模型全景", "The field"))}</h3>
        <div class="wb-legend">${key('<i class="wb-key is-dot"></i>', say("模型", "Model"))}${key('<i class="wb-key is-ref"></i>', say("参照 / 自动选型", "Reference / auto-selected"), "refmark")}${
          key('<i class="wb-key is-line"></i>', say("基线 · 目标 · 预算", "Baseline · target · budget"), "baseline")}</div></header>
        ${heads ? `<div class="wb-recs">${heads}</div>` : ""}<div class="wb-lanes" id="wbLanes"></div></section>`;
  }

  // The headline figures: the lowest on record among the models that are not references. Each opens its model.
  function records() {
    const base = research?.baseline, f = ui.filter, pool = (k) => list.filter((m) => m[k] && !m.ref), out = [];
    const low = (items, get) => items.reduce((a, b) => (get(b) < get(a) ? b : a));
    const delta = (v, of, label) => { if (!of) return ""; const g = Math.round((v / of - 1) * 100);
      return `<b class="wb-delta" data-better="${g < 0}" data-ds-tip="${e(label)}">${g > 0 ? "+" : g < 0 ? "−" : ""}${Math.abs(g)}%</b>`; };
    const rec = (label, m, figure, unit, note, extra = "") => `<button class="wb-rec" data-model="${e(m.id)}" type="button" style="--d:${out.length * 70}ms">
      <span>${e(label)}</span>${extra}<strong>${figure}${unit ? `<small>${e(unit)}</small>` : ""}</strong><em>${e(note)}</em></button>`;
    const life = pool("life"), warn = pool("warn");
    if ((f === "all" || f === "life") && life.length) {
      const a = low(life, (m) => m.life.mae), b = low(life, (m) => m.life.last2h), c = low(life, (m) => Math.abs(m.life.coverage - 0.8));
      out.push(rec(say("最低全程误差", "Lowest overall error"), a, count(a.life.mae, 2), "h", a.name, delta(a.life.mae, base?.mae, say(`常数基线 ${h(base?.mae)} h`, `Constant baseline ${h(base?.mae)} h`))));
      out.push(rec(say("最低末 2 小时误差", "Lowest last-2 h error"), b, count(b.life.last2h, 2), "h", b.name, delta(b.life.last2h, base?.last2h, say(`常数基线 ${h(base?.last2h)} h`, `Constant baseline ${h(base?.last2h)} h`))));
      out.push(rec(say("区间覆盖最接近 80%", "Coverage nearest 80%"), c, count(Math.round(c.life.coverage * 100), 0), "%", c.name));
    }
    if ((f === "all" || f === "warn") && warn.length) {
      const share = (m) => m.warn.hit / m.warn.total, a = warn.reduce((x, y) => (share(y) > share(x) || (share(y) === share(x) && y.warn.per100 < x.warn.per100) ? y : x));
      out.push(rec(say("提前命中最多", "Most caught ahead"), a, `${a.warn.hit}<i>/</i>${a.warn.total}`, "", `${a.name} · ${say("误报", "false")} ${h(a.warn.per100, 1)} / 100 h`));
      if (f === "warn") {
        const some = warn.filter((m) => m.warn.hit > 0), b = low(some.length ? some : warn, (m) => m.warn.per100);
        out.push(rec(say("有命中且误报最少", "Fewest false alarms with a catch"), b, count(b.warn.per100, 1), "/ 100 h", `${b.name} · ${say("命中", "caught")} ${b.warn.hit} / ${b.warn.total}`));
      }
    }
    return out.join("");
  }

  // Every model on shared axes, one lane a figure. Where points would overlap they step off the line, so a lane is also
  // the distribution of that figure. A dashed mark is what the lane is measured against (baseline, target, budget).
  // The lit edge of a lane is the side a model wants to be on; the light fades away from it.
  function drawField() {
    const host = $("wbLanes");
    if (!host || !host.clientWidth) return;
    const lanes = METRICS.filter((mt) => mt.lane && shown(mt));
    const W = host.clientWidth, slim = W < 520, x0 = slim ? 14 : 148, x1 = W - 18, R = 4, STEP = R * 2 + 1;
    // Points step off the line in rows; a lane gets as many rows as its densest stretch needs at this width (five to nine).
    // Two points may touch by a pixel or two (each is ringed with the surface) before a lane grows taller.
    const settle = (pts, slots) => { const placed = []; let clear = true;
      for (const p of pts) { let slot = 0, room = -1;
        for (const s of slots) { const near = Math.min(Infinity, ...placed.map((q) => Math.hypot(q.x - p.x, q.y - s * STEP))); if (near >= STEP) { slot = s; room = Infinity; break; } if (near > room) { room = near; slot = s; } }
        clear &&= room >= STEP - 2.5; p.y = slot * STEP; placed.push(p); }
      return clear; };
    const span = (mt) => { const ax = axisOf(mt); return list.filter((m) => mt.get(m) != null).map((m) => ({ m, v: mt.get(m), x: x0 + ax.at(mt.get(m)) * (x1 - x0) })).sort((a, b) => a.x - b.x); };
    const rows = (k) => Array.from({ length: k * 2 + 1 }, (_, i) => (i % 2 ? -1 : 1) * Math.ceil(i / 2)), sets = lanes.map(span);
    const depth = sets.map((pts) => [2, 3, 4].find((k) => settle(pts, rows(k))) || 4), head = slim ? 24 : 2, bed = [], dots = [];
    const num = (mt, v, step) => (mt.share ? pct(v) : h(v, step < 1 ? 1 : 0));
    spots = new Map();
    // On the wide stage the lanes share the height the stage has left, so the field ends where the list does.
    const box = $("wbMain"), natural = depth.reduce((a, k) => a + head + (k * STEP + R + 4) * 2 + 23, 0);
    const free = getComputedStyle(box).overflowY === "visible" ? 0 : box.clientHeight - (host.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop) - natural - 40;
    const air = Math.max(0, Math.min(48, free / lanes.length));
    let n = 0, top = air / 2;
    lanes.forEach((mt, i) => {
      const half = depth[i] * STEP + R + 4, ax = axisOf(mt), cy = top + head + half, X = (v) => x0 + ax.at(v) * (x1 - x0), name = say(mt.zh, mt.en);
      const aim = mt.better === "target" ? say(`目标 ${pct(ax.ref)}`, `target ${pct(ax.ref)}`) : mt.better === "low" ? say("越低越好", "lower is better") : say("越高越好", "higher is better");
      const sub = `${mt.unit ? `${mt.unit} · ` : ""}${aim}`, by = (cy + half).toFixed(1);
      bed.push(`<rect class="lane-bed" x="${x0 - 12}" y="${cy - half}" width="${x1 - x0 + 24}" height="${half * 2}" rx="12"/>`);
      if (mt.better === "target") bed.push(`<rect class="lane-glow" x="${(X(ax.ref) - 70).toFixed(1)}" y="${cy - half}" width="140" height="${half * 2}" fill="url(#wbAim)"/>`);
      else bed.push(`<rect class="lane-glow" x="${x0 - 12}" y="${cy - half}" width="${x1 - x0 + 24}" height="${half * 2}" rx="12" fill="url(#${mt.better === "low" ? "wbLow" : "wbHigh"})"/><rect class="lane-goal" x="${mt.better === "low" ? x0 - 12 : x1 + 9}" y="${cy - half + 9}" width="3" height="${half * 2 - 18}" rx="1.5"/>`);
      bed.push(`<line class="lane-track" x1="${x0}" x2="${x1}" y1="${cy}" y2="${cy}"/>`);
      bed.push(slim ? `<text class="lane-name" x="2" y="${top + 15}" tabindex="0" data-ds-tip="${e(tip(mt.gloss))}">${e(name)}</text><text class="lane-sub" x="${x1 + 12}" y="${top + 15}" text-anchor="end">${e(sub)}</text>`
        : `<text class="lane-name" x="2" y="${cy - 3}" tabindex="0" data-ds-tip="${e(tip(mt.gloss))}">${e(name)}</text><text class="lane-sub" x="2" y="${cy + 15}">${e(sub)}</text>`);
      const step = mt.share ? 0.25 : [0.5, 1, 2, 5].find((t) => (ax.hi - ax.lo) / t <= (slim ? 5 : 8)) || 10, rx = ax.ref == null || ax.off(ax.ref) ? null : X(ax.ref);
      for (let v = Math.ceil(ax.lo / step - 1e-9) * step || 0; v <= ax.hi + 1e-9; v += step) {
        const x = X(v).toFixed(1);
        bed.push(`<line class="lane-grid" x1="${x}" x2="${x}" y1="${cy - half + 7}" y2="${cy + half - 7}"/><line class="lane-tick" x1="${x}" x2="${x}" y1="${cy + half - 5}" y2="${by}"/>`);
        if (rx == null || Math.abs(X(v) - rx) > 30) bed.push(`<text class="lane-num" x="${x}" y="${cy + half + 15}" text-anchor="middle">${num(mt, v, step)}</text>`);
      }
      if (rx != null) bed.push(`<line class="lane-ref" x1="${rx.toFixed(1)}" x2="${rx.toFixed(1)}" y1="${cy - half + 4}" y2="${by}"/><text class="lane-num is-ref" x="${rx.toFixed(1)}" y="${cy + half + 15}" text-anchor="middle">${mt.share ? pct(ax.ref) : h(ax.ref, mt.d)}</text>`);
      const pts = sets[i];
      settle(pts, rows(depth[i]));
      for (const p of pts) {
        const at = spots.get(p.m.id) || [];
        at.push({ x: p.x, y: cy + p.y, text: mt.text(p.m) });
        spots.set(p.m.id, at);
        const far = ax.off(p.v), mark = far ? `<path class="dot" d="M-2 -3.500 2 0 -2 3.500"/>` : p.m.ref ? `<path class="dot" d="M0 -5.500 5.500 0 0 5.500 -5.500 0Z"/>` : `<circle class="dot" r="${R}"/>`;
        dots.push(`<g class="wb-pt${p.m.ref ? " is-ref" : ""}${far ? " is-off" : ""}" data-model="${e(p.m.id)}" transform="translate(${p.x.toFixed(1)} ${(cy + p.y).toFixed(1)})" style="--d:${Math.min(700, n++ * 7)}ms"
          data-ds-tip="${e(`${p.m.name} · ${name} ${mt.text(p.m)}${mt.unit ? ` ${mt.unit}` : ""}`)}"><circle class="hit" r="${R + 4}"/><circle class="halo" r="${R + 5}"/>${mark}</g>`);
      }
      top += head + half * 2 + 23 + air;
    });
    const H = top - 4 - air / 2;
    host.style.height = `${H}px`;
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${e(say("模型全景：每个模型在各项指标上的位置", "The field: where every model stands on each figure"))}">
      <defs><linearGradient id="wbLow" x1="0" x2="1" y1="0" y2="0"><stop offset="0" class="glow-a"/><stop offset="0.55" class="glow-b"/></linearGradient>
        <linearGradient id="wbHigh" x1="1" x2="0" y1="0" y2="0"><stop offset="0" class="glow-a"/><stop offset="0.55" class="glow-b"/></linearGradient>
        <linearGradient id="wbAim" x1="0" x2="1" y1="0" y2="0"><stop offset="0" class="glow-b"/><stop offset="0.5" class="glow-a"/><stop offset="1" class="glow-b"/></linearGradient></defs>
      ${bed.join("")}<g id="wbLinks"></g>${dots.join("")}<g id="wbTags"></g></svg>`;
    sync();
  }

  // A model is one thing in several places: its points, its row, its headline. `hot` is under the pointer, ui.model is open.
  function sync() {
    const root = $("wbAtlas");
    if (!root) return;
    root.querySelectorAll("[data-model]").forEach((n) => { const id = n.dataset.model; n.classList.toggle("is-hot", id === hot); n.classList.toggle("is-sel", id === ui.model);
      if (n.classList.contains("wb-row")) n.setAttribute("aria-pressed", id === ui.model); });
    const links = $("wbLinks"), tags = $("wbTags"), host = $("wbLanes");
    if (!links) return;
    const path = (id, cls) => { const at = spots.get(id); if (!at || at.length < 2) return ""; let d = `M${at[0].x.toFixed(1)} ${at[0].y.toFixed(1)}`;
      for (let i = 1; i < at.length; i++) { const a = at[i - 1], b = at[i], my = ((a.y + b.y) / 2).toFixed(1); d += `C${a.x.toFixed(1)} ${my} ${b.x.toFixed(1)} ${my} ${b.x.toFixed(1)} ${b.y.toFixed(1)}`; }
      return `<path class="link ${cls}" d="${d}" pathLength="1"/>`; };
    const who = hot || ui.model, W = host.clientWidth;
    links.innerHTML = (ui.model && ui.model !== hot ? path(ui.model, "is-sel") : "") + (hot ? path(hot, hot === ui.model ? "is-sel" : "is-hot") : "");
    tags.innerHTML = who ? (spots.get(who) || []).map((p) => `<text class="tag" x="${Math.max(20, Math.min(W - 20, p.x)).toFixed(1)}" y="${(p.y - 10).toFixed(1)}" text-anchor="middle">${e(p.text)}</text>`).join("") : "";
    host.classList.toggle("has-focus", !!who);
  }

  // Figures count up once when they enter; what was rendered is what they end on.
  function countUp(root) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const items = [...root.querySelectorAll("[data-count]")].map((n) => [n, +n.dataset.count, +n.dataset.d, n.textContent]);
    let t0 = 0;
    const frame = (now) => { t0 ||= now; const k = Math.min(1, (now - t0) / 700), ease = 1 - (1 - k) ** 3;
      for (const [n, v, d, text] of items) if (n.isConnected) n.textContent = k === 1 ? text : fmt(v * ease, d);
      if (k < 1) requestAnimationFrame(frame); };
    if (items.length) requestAnimationFrame(frame);
  }

  // ---- one model: its record ---------------------------------------------------------------------
  function inspector(m) {
    const base = research?.baseline, budget = falseBudget(), fwd = (v) => (v == null ? null : say(`时间前向 ${v}`, `forward ${v}`));
    const notes = {
      mae: () => [base && say(`基线 ${h(base.mae)}`, `baseline ${h(base.mae)}`), fwd(m.life.fwd ? h(m.life.fwd.mae) : null)],
      last2h: () => [base && say(`基线 ${h(base.last2h)}`, `baseline ${h(base.last2h)}`), fwd(m.life.fwd ? h(m.life.fwd.last2h) : null)],
      coverage: () => [say("目标 80%", "target 80%"), fwd(m.life.fwd ? pct(m.life.fwd.coverage) : null)],
      hit: () => [say(`迟报 ${m.warn.late} · 漏报 ${m.warn.missed}`, `late ${m.warn.late} · missed ${m.warn.missed}`), fwd(m.warnFwd ? `${m.warnFwd.hit} / ${m.warnFwd.total}` : null)],
      per100: () => [say(`${m.warn.false} 次 / ${h(m.warn.hours, 0)} h`, `${m.warn.false} in ${h(m.warn.hours, 0)} h`), budget == null ? null : say(`预算 ${h(budget, 1)}`, `budget ${h(budget, 1)}`)],
      risk: () => [m.risk.tree == null ? null : say(`树模型 ${m.risk.tree} / ${m.risk.total}`, `trees ${m.risk.tree} / ${m.risk.total}`)],
    };
    // A figure, then where it falls among every model that has it: faint marks are the others, the dashed one the reference.
    const tile = (mt, i) => {
      const v = mt.get(m), ax = axisOf(mt), pool = list.filter((x) => mt.get(x) != null), rank = 1 + pool.filter((x) => merit(mt, mt.get(x)) < merit(mt, v) - 1e-9).length;
      const label = mt.key === "hit" ? `${term(say("提前命中", "On time"), "hit")} · ${m.warn.protocol === "frozen" ? term(say("测试周期", "test cycles"), "frozen") : term(say("留一周期", "leave one out"), "loco")}` : mt.key === "per100" ? term(say("误报", "False alarms"), "false") : term(say(mt.zh, mt.en), mt.gloss);
      const figure = mt.key === "coverage" ? `${count(Math.round(v * 100), 0)}<small>%</small>` : mt.share ? e(mt.text(m)).replace(" / ", "<i>/</i>")
        : `${count(v, mt.d)}<small>${e(mt.key === "per100" ? say("/ 100 h", "per 100 h") : mt.unit)}</small>`;
      const place = say(`第 ${rank} / ${pool.length}`, `#${rank} of ${pool.length}`), left = (x) => `${(ax.at(x) * 100).toFixed(1)}%`;
      const strip = pool.length < 2 ? "" : `<div class="wb-strip" data-better="${mt.better}" role="img" aria-label="${e(place)}">${pool.filter((x) => x !== m).map((x) => `<i style="left:${left(mt.get(x))}"></i>`).join("")}${
        ax.ref == null || ax.off(ax.ref) ? "" : `<i class="ref" style="left:${left(ax.ref)}"></i>`}<i class="me" style="left:${left(v)}"></i></div>`;
      const rest = notes[mt.key]().filter(Boolean).map(e).join(" · ");
      return `<div class="wb-out" style="--d:${i * 60}ms"><span>${label}</span><strong>${figure}</strong>${strip}<em>${pool.length < 2 ? "" : `<b>${e(place)}</b>`}${rest}</em></div>`;
    };
    const mine = METRICS.filter((mt) => mt.get(m) != null), at = order.indexOf(m.id);
    const tool = (attr, name, label, cls = "") => `<button class="wb-icon${cls}" ${attr} aria-label="${e(label)}" data-ds-tip="${e(label)}" type="button">${icon(name)}</button>`;
    const sec = (title, body, tools = "") => `<section class="wb-sec"><header><h3>${title}</h3>${tools}</header>${body}</section>`;
    const parts = [`<header class="wb-ins-head"><div class="wb-ins-id"><span class="wb-gen">${e(m.gen)}</span>${m.kind ? `<span class="wb-sub">${e(m.kind)}</span>` : ""}</div>
      <div class="wb-ins-tools"><span class="wb-sub" id="wbInsAt">${at < 0 ? "" : `${at + 1} / ${order.length}`}</span>${tool('data-step="-1"', "chevron", say("上一个模型", "Previous model"), " is-prev")}${tool('data-step="1"', "chevron", say("下一个模型", "Next model"), " is-next")}${
        tool("data-close", "close", say("返回全部模型", "Back to all models"))}</div><h2 id="wbInsName">${e(m.label)}</h2></header>`,
      `<div class="wb-outs" data-n="${mine.length}">${mine.map(tile).join("")}</div>`];
    const lives = (research?.cycles || []).filter((c) => c.actual), traj = research?.trajectories?.[m.id];
    if (m.life && traj && lives.length) {
      ui.cycle = lives.some((c) => c.id === ui.cycle) ? ui.cycle : lives[0].id;
      parts.push(sec(e(say("逐周期预测", "Through one cycle")), `${seg("wbCycles", lives.map((c) => [c.id, c.id, m.cycles?.[c.id] == null ? "" : `${h(m.cycles[c.id], 1)} h`]), ui.cycle, "cycle", " is-wrap")}<div class="wb-chart tall" id="wbTraj"></div>`));
    }
    const evs = m.warn?.cell ? ends().map((ev) => ({ ...ev, c: m.warn.cell(ev.id) })).filter((ev) => ev.c) : [];
    if (evs.length) {
      const pick = m.cases ? evs.filter((ev) => record.electrode.cases.some((c) => c.event === ev.id)) : [];
      if (m.cases) ui.event = pick.some((ev) => ev.id === ui.event) ? ui.event : (pick.find((ev) => ev.c.counted) || pick[0])?.id;
      const pill = (c) => `<span class="wb-ev ${outcomeKey(c)}${c.counted ? "" : " is-in"}"><i></i>${c.lead_minutes == null ? "" : `<b>${fmt(c.lead_minutes, 0)}′</b>`}</span>`;
      const why = (c) => e([outcome(c), c.lead_minutes == null ? "" : say(`提前 ${fmt(c.lead_minutes, 0)} 分钟`, `${fmt(c.lead_minutes, 0)} min ahead`), c.counted ? "" : tip(c.split === "train" ? "intrain" : "inval")].filter(Boolean).join(" · "));
      const item = (ev) => { const inner = `<b>${date(ev.time)}</b><small>${e(ev.cycle)}</small>${pill(ev.c)}`, can = pick.includes(ev);
        return can ? `<button class="wb-end${ev.id === ui.event ? " is-active" : ""}" aria-pressed="${ev.id === ui.event}" data-event="${ev.id}" data-ds-tip="${why(ev.c)}" type="button">${inner}</button>`
          : `<span class="wb-end" tabindex="0" data-ds-tip="${why(ev.c)}">${inner}</span>`; };
      const key = (cls, text) => `<span><i class="wb-ev ${cls}"><i></i></i>${e(text)}</span>`;
      parts.push(sec(e(say("逐次到寿", "Each end of life")), `<div class="wb-ends" id="wbEnds">${evs.map(item).join("")}</div>${m.cases ? `<div class="wb-chart tall" id="wbCase"></div>` : ""}`,
        `<div class="wb-legend">${key("met", say("提前命中 · 分钟", "On time · minutes"))}${key("late", say("迟报", "Late"))}${key("missed", say("漏报", "Missed"))}${evs.some((ev) => !ev.c.counted) ? key("met is-in", say("不计分", "Unscored")) : ""}</div>`));
    }
    if (m.risk) {
      const ap = (v) => (v == null ? "—" : `<span class="wb-ap"><i style="--v:${Math.round(v * 100)}%"></i>${fmt(v, 3)}</span>`);
      const caught = (k, total) => (k == null ? "—" : `<span class="wb-caught">${hits(k, total)}<b>${k} / ${total}</b></span>`);
      parts.push(sec(e(say("按风险类别 · 留出的一周", "By risk · the hold-out week")), `<div class="wb-scroll"><table class="wb-table"><thead><tr><th class="text" scope="col">${e(say("风险", "Risk"))}</th><th class="text" scope="col">${e(say("模型", "Model"))}</th>
        <th scope="col">${term(say("提前报出", "Alarmed ahead"), "risk")}</th><th scope="col">${term(say("误报 / 100 h", "False / 100 h"), "false")}</th><th scope="col">${term("AP", "ap")}</th></tr></thead><tbody>${m.risk.rows.flatMap((x) => [
          `<tr><td class="text group" rowspan="2">${e(pair(TASK, x.k))}</td>${td(e(say("神经网络", "Neural network")), "text")}${td(caught(x.net, x.events))}${td(x.netFalse == null ? "—" : fmt(x.netFalse, 1))}${td(ap(x.netAp))}</tr>`,
          `<tr class="is-off">${td(e(say(`树模型 ${x.algo}`, `Trees ${x.algo}`)), "text")}${td(caught(x.tree, x.events))}${td(fmt(x.treeFalse, 1))}${td(ap(x.treeAp))}</tr>`]).join("")}</tbody></table></div>`));
    }
    return parts.join("");
  }

  function trajectory(m) {
    const c = research.cycles.find((v) => v.id === ui.cycle), line = research.trajectories[m.id]?.[c.id];
    if (!line) { $("wbTraj").innerHTML = `<p class="wb-none">${e(say("没有该周期的留出预测", "No held-out prediction of this cycle"))}</p>`; return; }
    const x = c.actual.map((v) => +(c.actual[0] - v).toFixed(2)), colour = P2.color("--ds-series-1"), top = Math.max(c.actual[0], ...line[1]) * 1.18;
    draw("wbTraj", [
      { x, y: line[0], type: "scatter", mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x, y: line[2], name: say("10–90% 范围", "10–90% range"), type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: colour + "33", hoverinfo: "skip" },
      { ...P2.line(x, line[1], say("预测（中位）", "Predicted (median)")), hovertemplate:'%{y:,.1f} h<extra>%{fullData.name}</extra>', line: { width: 2, color: colour } },
      { ...P2.line(x, c.actual, say("实际剩余", "Actual remaining")), hovertemplate:'%{y:,.1f} h<extra>%{fullData.name}</extra>', line: { width: 2, color: P2.color("--ds-on-surface"), dash: "dot" } },
    ], { margin: { l: 52, r: 12, t: 34, b: 46 }, legend: { orientation: "h", y: 1.13, x: 0 },
      xaxis: { title: { text: say("已加工小时", "Hours processed"), font: { size: 12 } }, showgrid: false, ticksuffix: " h" },
      yaxis: { range: [0, top], nticks: 6, ticksuffix: " h", title: { text: say("剩余加工小时", "Remaining hours"), font: { size: 12 } } } });
  }

  // GRU-16 around one end of life: the score above, the voltage below, on one time axis.
  function eventChart() {
    const el = record.electrode, ev = el.data.events.find((v) => v.id === ui.event), c = el.cases.find((v) => v.event === ui.event), limit = el.summary.threshold;
    if (!c) { $("wbCase").innerHTML = ""; return; }
    const ink = P2.color("--ds-on-surface"), soft = P2.color("--ds-outline"), note = { size: 12, color: P2.color("--ds-on-surface-variant") };
    const vline = (x, dash) => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: ink, width: 1, dash } });
    const hline = (y, yref) => ({ type: "line", xref: "paper", x0: 0, x1: 1, yref, y0: y, y1: y, line: { color: soft, width: 1, dash: "dash" } });
    const at = c.alarms.map((t) => c.t.indexOf(t)).filter((i) => i >= 0);
    draw("wbCase", [
      { ...P2.line(c.t, c.score, say("末期评分", "End-of-life score")), hovertemplate:'%{y:.3f}<extra>%{fullData.name}</extra>', line: { width: 2, color: P2.color("--ds-series-1") }, yaxis: "y" },
      { type: "scatter", mode: "markers", name: say("报警", "Alarm"), x: at.map((i) => c.t[i]), y: at.map((i) => c.score[i]), yaxis: "y",
        marker: { symbol: "triangle-up", size: 12, color: ink, line: { width: 2, color: P2.color("--ds-card") } } },
      { ...P2.line(c.t, c.voltage, say("电压 60 秒均值 (V)", "Voltage 60 s mean (V)")), hovertemplate:'%{y:,.2f} V<extra>%{fullData.name}</extra>', line: { width: 2, color: P2.color("--ds-series-2") }, yaxis: "y2" },
    ], { margin: { l: 48, r: 14, t: 24, b: 32 }, showlegend: false, xaxis: { tickformat: "%H:%M", showgrid: false },
      yaxis: { domain: [0.54, 1], range: [0, 1.06], nticks: 4, title: { text: say("评分", "Score"), font: { size: 12 } } }, yaxis2: { domain: [0, 0.42], nticks: 4, title: { text: say("电压 V", "Voltage V"), font: { size: 12 } } },
      shapes: [vline(ev.time, "solid"), vline(ev.deadline, "dot"), hline(limit, "y"), hline(51, "y2")],
      annotations: [{ x: ev.time, yref: "paper", y: 1, yanchor: "bottom", text: say("到寿", "End"), showarrow: false, font: { color: ink, size: 12 } },
        { x: ev.deadline, yref: "paper", y: 1, yanchor: "bottom", xanchor: "right", text: say("−20 分钟", "−20 min"), showarrow: false, font: { color: ink, size: 12 } },
        { xref: "paper", x: 0, xanchor: "left", yref: "y", y: limit, yanchor: "top", text: say(`阈值 ${fmt(limit, 2)}`, `threshold ${fmt(limit, 2)}`), showarrow: false, font: note },
        { xref: "paper", x: 0, xanchor: "left", yref: "y2", y: 51, yanchor: "bottom", text: "51 V", showarrow: false, font: note }] });
  }

  // ---- shell -----------------------------------------------------------------------------------
  const current = () => list.find((m) => m.id === ui.model) || null;
  // On a narrow sheet the record covers the rest instead of standing beside it.
  const covering = () => { const p = $("wbInspect"); return !!p && !p.hidden && getComputedStyle(p).position === "absolute"; };
  function showRail() {
    const top = $("wbList")?.scrollTop || 0;
    P2StableDOM($("wbRail"),rail());
    window.DS?.scan($("wbRail"));
    if (window.P2StudioNav) {
      const nav = $("wbFilter");
      P2StudioNav.mount(nav);
      requestAnimationFrame(() => { if (nav.isConnected) P2StudioNav.reveal(nav); });
    }
    $("wbList").scrollTop = top;
    const at = order.indexOf(ui.model);
    if ($("wbInsAt")) $("wbInsAt").textContent = at < 0 ? "" : `${at + 1} / ${order.length}`;
  }
  function showMain(enter) {
    const root = $("wbMain");
    root.innerHTML = main();
    root.classList.toggle("is-enter", enter);
    if (enter) { countUp(root); setTimeout(() => root.classList.remove("is-enter"), 1500); }
    drawField();
    sync();
  }
  // The stage holds the field, or the record of the model that is open.
  function showModel() {
    const m = current(), panel = $("wbInspect");
    $("wbAtlas").classList.toggle("has-model", !!m);
    panel.hidden = !m;
    panel.innerHTML = m ? inspector(m) : "";
    panel.scrollTop = 0;
    if (m) {
      if ($("wbTraj")) trajectory(m);
      if ($("wbCase") && ui.event) eventChart();
      countUp(panel);
    }
    $("wbMain").inert = $("wbRail").inert = covering();
    drawField();  // the field comes back with a size when the record closes
    sync();
  }
  function select(id, from) {
    const was = ui.model, row = (which) => $("wbRail").querySelector(`[data-model="${CSS.escape(which)}"]`);
    ui.model = id && id !== was ? id : from === "step" ? id : null;
    showModel();
    if (covering()) $("wbInspect").focus({ preventScroll: true });  // the rest is inert behind it
    else if (ui.model) row(ui.model)?.scrollIntoView({ block: "nearest" });
    if (!ui.model && was) row(was)?.focus({ preventScroll: true });
  }
  function render() {
    $("wbTitle").textContent = say("训练工作台", "Training workbench");
    document.title = say("HA 训练工作台", "HA training workbench");
    $("wbMenuRealtime").textContent = say("实时预测", "Realtime prediction");
    if (record === null) { sheet().innerHTML = `<div class="wb-atlas"><div class="wb-main"><div class="wb-card ds-skeleton wb-skeleton"></div></div></div>`; return; }
    list = build();
    axes.clear();
    if (!list.length) { sheet().innerHTML = `<div class="wb-empty"><h2>${e(say("这台服务器没有挂载训练记录", "No training records are mounted on this server"))}</h2></div>`; return; }
    if (!current()) ui.model = null;
    hot = null;
    const fresh = !$("wbAtlas");
    sheet().innerHTML = `<div class="wb-atlas" id="wbAtlas"><aside class="wb-rail" id="wbRail" aria-label="${e(say("全部模型", "All models"))}"></aside><div class="wb-main" id="wbMain"></div>
      <aside class="wb-inspect" id="wbInspect" aria-labelledby="wbInsName" tabindex="-1" hidden></aside></div>`;
    showRail();
    showMain(fresh);
    showModel();
  }
  P2.guard(async () => {
    P2.bindPrefs(render);
    const act = (ev) => {
      const key = ev.type === "keydown";
      const hit = (sel) => ev.target.closest(sel), step = (by) => { const i = order.indexOf(ui.model), n = order.length; if (n) select(order[(i + by + n) % n], "step"); };
      if (key && ev.key === "Escape" && ui.model) return select(null);
      let t;
      // With a record open the arrow keys walk through the models, in the order of the list; up and down also move along the list itself.
      if (key && /^Arrow(Up|Down)$/.test(ev.key) && (t = hit("button.wb-row"))) { ev.preventDefault(); const rows = [...$("wbList").querySelectorAll("button.wb-row")], next = rows[rows.indexOf(t) + (ev.key === "ArrowUp" ? -1 : 1)];
        if (next) { next.focus(); if (ui.model) select(next.dataset.model, "step"); } return; }
      if (key && ui.model && /^Arrow(Left|Right)$/.test(ev.key) && !hit("input, select, textarea, .js-plotly-plot")) { ev.preventDefault(); return step(ev.key === "ArrowLeft" ? -1 : 1); }
      if (key && ev.key !== "Enter") return;
      if (key && ev.target.tagName === "BUTTON") return;  // a button reports Enter as a click of its own
      if (hit("[data-close]")) return select(null);
      if ((t = hit("[data-step]"))) return step(+t.dataset.step);
      if (hit("[data-sort]")) { ui.dir = ui.dir === 0 ? 1 : ui.dir === 1 ? -1 : 0; showRail(); return sync(); }  // as built, best first, worst first
      if ((t = hit("button[data-filter]"))) { ui.filter = t.dataset.filter; showRail(); showMain(false);
        return !ui.model && !$("wbLanes") && order.length ? select(order[0]) : null; }  // a task with no field (one model): open what there is
      const mark = (attr, value) => t.parentNode.querySelectorAll(`button[data-${attr}]`).forEach((b) => { b.classList.toggle("is-active", b.dataset[attr] === value); b.setAttribute("aria-pressed", b.dataset[attr] === value); });
      if ((t = hit("[data-cycle]"))) { ui.cycle = t.dataset.cycle; mark("cycle", ui.cycle); return trajectory(current()); }
      if ((t = hit("button[data-event]"))) { ui.event = t.dataset.event; mark("event", ui.event); return eventChart(); }
      // A tap on a term explains it (ds-motion.js); it is not a tap on the row around it.
      if (!key && ev.pointerType === "touch" && hit("[data-ds-tip]:not([data-model])")) return;
      if ((t = hit("[data-model]"))) select(t.dataset.model);
    };
    sheet().addEventListener("click", act);
    sheet().addEventListener("keydown", act);
    new MutationObserver(render).observe(document.documentElement, { attributes: true, attributeFilter: ["lang", "data-theme"] });
    // A view drawn while its frame was hidden (the portal warms pages up) has no figures yet: draw it again once it has a size.
    let width = 0;
    new ResizeObserver(() => { const w = sheet().clientWidth && sheet().clientWidth * 10000 + sheet().clientHeight, was = width; width = w; if (!was && w) render(); else if (w !== was && $("wbMain")) { $("wbMain").inert = $("wbRail").inert = covering(); drawField(); } }).observe(sheet());
    const light = (id) => { if (id === hot) return; hot = id; sync(); };
    sheet().addEventListener("pointerover", (ev) => { if (ev.pointerType !== "touch") light(ev.target.closest?.("#wbAtlas [data-model]")?.dataset.model || null); });
    sheet().addEventListener("pointerleave", () => light(null));
    render(); P2.plotly().catch(() => {});
    // training.html starts the two requests before the scripts arrive.
    const [experiments, studies] = await Promise.all([
      (window.__wbRecord || P2.api("/api/real/experiments")).catch(() => null),
      (window.__wbResearch || fetch("/static/research/life-research.json?v=20261123-v10").then((r) => (r.ok ? r.json() : null))).catch(() => null),
    ]);
    record = experiments || {};
    research = studies;
    render();
  })();
})();
